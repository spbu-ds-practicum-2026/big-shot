import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api_gateway.cluster import ShardController
from common.config import load_seed_events, shard_for_event
from common.middleware import DropResponseMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("api-gateway")


class HoldBody(BaseModel):
    event_id: str
    seat_id: str
    user_id: str


class ConfirmBody(BaseModel):
    event_id: str
    booking_id: str
    user_id: str


class GatewayRuntime:
    def __init__(self):
        self.seed_events = load_seed_events()
        self.events_by_id = {ev["event_id"]: ev for ev in self.seed_events}
        self.gateway_timeout = float(os.getenv("GATEWAY_TIMEOUT_SECONDS", "3.0"))
        self.poll_interval = float(os.getenv("HEALTH_POLL_INTERVAL_SECONDS", "1.0"))
        self.failover_threshold = int(os.getenv("FAILOVER_ERROR_THRESHOLD", "3"))

        shard0_nodes = os.getenv("SHARD0_NODES", "http://shard0-n1:8000,http://shard0-n2:8000").split(",")
        shard1_nodes = os.getenv("SHARD1_NODES", "http://shard1-n1:8000,http://shard1-n2:8000").split(",")

        self.shards: dict[int, ShardController] = {
            0: ShardController(0, shard0_nodes, self.poll_interval, self.failover_threshold),
            1: ShardController(1, shard1_nodes, self.poll_interval, self.failover_threshold),
        }
        self.http_client: httpx.AsyncClient | None = None

    def get_shard(self, event_id: str) -> ShardController:
        return self.shards[shard_for_event(event_id)]


runtime: GatewayRuntime | None = None


def get_runtime() -> GatewayRuntime:
    assert runtime is not None
    return runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    runtime = GatewayRuntime()
    runtime.http_client = httpx.AsyncClient(limits=httpx.Limits(max_keepalive_connections=0))
    for sc in runtime.shards.values():
        await sc.start()
    logger.info("API Gateway started")
    try:
        yield
    finally:
        for sc in runtime.shards.values():
            await sc.stop()
        if runtime.http_client:
            await runtime.http_client.aclose()


fastapi_app = FastAPI(title="TicketNode API Gateway", lifespan=lifespan)


@fastapi_app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": "BAD_REQUEST", "detail": str(exc)})


def _shard_unavailable() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"error": "SHARD_UNAVAILABLE", "detail": "Shard is temporarily unavailable"},
        headers={"Retry-After": "5"},
    )


@fastapi_app.get("/api/v1/events")
async def list_events():
    rt = get_runtime()
    return [{"event_id": ev["event_id"], "title": ev["title"]} for ev in rt.seed_events]


@fastapi_app.get("/api/v1/cluster/status")
async def cluster_status():
    rt = get_runtime()
    return {f"shard_{sid}": sc.snapshot_info() for sid, sc in rt.shards.items()}


@fastapi_app.get("/api/v1/events/{event_id}/seats")
async def get_event_seats(event_id: str):
    rt = get_runtime()
    if event_id not in rt.events_by_id:
        return JSONResponse(status_code=404, content={"error": "EVENT_NOT_FOUND", "detail": f"Event {event_id} not found"})

    shard = rt.get_shard(event_id)
    assert rt.http_client is not None

    targets: list[str] = []
    if shard.mode == "IN_SYNC":
        if shard.follower_url:
            targets.append(shard.follower_url)
        if shard.leader_url:
            targets.append(shard.leader_url)
    elif shard.mode == "SWITCHING":
        if shard.follower_url:
            targets.append(shard.follower_url)
    else:
        if shard.leader_url:
            targets.append(shard.leader_url)
        elif shard.follower_url:
            targets.append(shard.follower_url)

    for target in targets:
        try:
            resp = await asyncio.wait_for(
                rt.http_client.get(
                    f"{target}/internal/seats/{event_id}",
                    timeout=httpx.Timeout(rt.gateway_timeout, connect=2.5),
                ),
                timeout=rt.gateway_timeout,
            )
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        except Exception as exc:
            logger.warning("Read seats from %s failed: %s", target, exc)
            continue

    return _shard_unavailable()


async def _proxy_write(
    event_id: str,
    internal_path: str,
    payload: dict[str, Any],
    idempotency_key: str | None,
) -> JSONResponse:
    if not idempotency_key:
        return JSONResponse(
            status_code=400,
            content={"error": "MISSING_IDEMPOTENCY_KEY", "detail": "Idempotency-Key header is required"},
        )

    rt = get_runtime()
    shard = rt.get_shard(event_id)
    if shard.mode in ("SWITCHING", "UNAVAILABLE", "INIT") or not shard.leader_url:
        return _shard_unavailable()

    assert rt.http_client is not None
    try:
        resp = await asyncio.wait_for(
            rt.http_client.post(
                f"{shard.leader_url}{internal_path}",
                json=payload,
                headers={
                    "Idempotency-Key": idempotency_key,
                    "X-Term": str(shard.term),
                },
                timeout=httpx.Timeout(rt.gateway_timeout, connect=2.5),
            ),
            timeout=rt.gateway_timeout,
        )
    except (
        asyncio.TimeoutError,
        httpx.HTTPError,
        OSError,
    ) as exc:
        logger.warning("Write proxy to %s%s failed: %s", shard.leader_url, internal_path, exc)
        return _shard_unavailable()

    shard.update_from_leader_headers(resp.headers)

    body = resp.json()
    if resp.status_code == 409 and body.get("error") in ("STALE_TERM", "NOT_LEADER"):
        logger.warning("Shard %d returned %s; refreshing shard status", shard.shard_id, body.get("error"))
        await shard.refresh_now()
        return _shard_unavailable()

    out_headers: dict[str, str] = {}
    if resp.headers.get("idempotent-replay") == "true":
        out_headers["Idempotent-Replay"] = "true"
    if resp.status_code == 503 and body.get("error") == "SHARD_UNAVAILABLE":
        out_headers["Retry-After"] = "5"

    return JSONResponse(status_code=resp.status_code, content=body, headers=out_headers)


@fastapi_app.post("/api/v1/bookings/hold")
async def hold_seat(
    body: HoldBody,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    return await _proxy_write(body.event_id, "/internal/hold", body.model_dump(), idempotency_key)


@fastapi_app.post("/api/v1/bookings/confirm")
async def confirm_booking(
    body: ConfirmBody,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    return await _proxy_write(body.event_id, "/internal/confirm", body.model_dump(), idempotency_key)


app = DropResponseMiddleware(fastapi_app, allow_request_header=True)
