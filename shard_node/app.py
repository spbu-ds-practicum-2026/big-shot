import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from common.config import (
    compute_request_hash,
    is_demo_faults_enabled,
    load_seed_events,
    now_ms,
)
from common.middleware import DropResponseMiddleware
from shard_node.storage import ShardStorage, StorageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(os.getenv("NODE_ID", "shard-node"))


class HoldRequest(BaseModel):
    event_id: str
    seat_id: str
    user_id: str


class ConfirmRequest(BaseModel):
    event_id: str
    booking_id: str
    user_id: str


class PromoteRequest(BaseModel):
    term: int
    peer_url: str | None = None


class FollowRequest(BaseModel):
    term: int
    leader_url: str


class ReplicateRequest(BaseModel):
    lsn: int
    term: int
    op: str
    payload: dict[str, Any]
    created_at: int | None = None


class PauseRequest(BaseModel):
    paused: bool


class DropAckRequest(BaseModel):
    count: int = 1


class RunExpiryRequest(BaseModel):
    booking_id: str | None = None


class NodeRuntime:
    def __init__(self):
        self.node_id = os.getenv("NODE_ID", "shard0-n1")
        self.shard_id = int(os.getenv("SHARD_ID", "0"))
        self.db_path = os.getenv("DB_PATH", f"/tmp/{self.node_id}.db")
        self.hold_ttl_ms = int(float(os.getenv("HOLD_TTL_SECONDS", "120")) * 1000)
        self.replicate_timeout = float(os.getenv("REPLICATE_TIMEOUT_SECONDS", "1.0"))
        self.seed_events = load_seed_events()

        self.storage = ShardStorage(self.db_path, self.shard_id, self.seed_events)
        self.write_lock = asyncio.Lock()

        self.peer_url: str | None = None
        self.leader_url: str | None = None
        self.follower_state: str = "LAGGING"
        self.replicated_lsn: int = 0

        # Debug fault flags (only active when DEMO_FAULTS=1)
        self.pause_replication: bool = False
        self.drop_replicate_ack_count: int = 0
        self.pause_expiry: bool = False

        self.catchup_event = asyncio.Event()
        self.http_client: httpx.AsyncClient | None = None
        self._tasks: list[asyncio.Task] = []

    def leader_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "X-Follower-State": self.follower_state,
            "X-Replicated-Lsn": str(self.replicated_lsn),
        }
        if extra:
            headers.update(extra)
        return headers

    async def replicate_entry(self, entry: dict[str, Any]) -> tuple[bool, int | None]:
        """Send a single WAL entry to Follower. Caller must hold write_lock."""
        if not self.peer_url or not self.http_client:
            return False, None
        try:
            resp = await self.http_client.post(
                f"{self.peer_url}/internal/replicate",
                json=entry,
                timeout=self.replicate_timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                return True, int(data.get("applied_lsn", entry["lsn"]))
            logger.warning("Replicate failed with status %s: %s", resp.status_code, resp.text)
            return False, None
        except Exception as exc:
            logger.warning("Replicate error to %s: %s", self.peer_url, exc)
            return False, None

    async def run_expiry_once(self, booking_id: str | None = None) -> int:
        async with self.write_lock:
            st = self.storage.get_replica_state()
            if st["role"] != "LEADER":
                return 0
            entries = self.storage.execute_expire_holds(now=now_ms(), booking_id=booking_id)
            for entry in entries:
                if self.follower_state == "IN_SYNC" and self.peer_url:
                    ok, rep_lsn = await self.replicate_entry(entry)
                    if ok:
                        self.replicated_lsn = max(self.replicated_lsn, rep_lsn or entry["lsn"])
                    else:
                        self.follower_state = "LAGGING"
            return len(entries)

    async def expiry_loop(self):
        cleanup_counter = 0
        while True:
            try:
                await asyncio.sleep(1.0)
                st = self.storage.get_replica_state()
                if st["role"] == "LEADER" and not self.pause_expiry:
                    await self.run_expiry_once()
                cleanup_counter += 1
                if cleanup_counter >= 60:
                    cleanup_counter = 0
                    async with self.write_lock:
                        self.storage.cleanup_expired_idempotency_keys()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Error in expiry_loop: %s", exc)

    async def catchup_loop(self):
        while True:
            try:
                try:
                    await asyncio.wait_for(self.catchup_event.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                self.catchup_event.clear()

                if self.pause_replication:
                    continue

                st = self.storage.get_replica_state()
                if st["role"] != "FOLLOWER" or not self.leader_url or not self.http_client:
                    continue

                await self._catchup_step()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Error in catchup_loop: %s", exc)

    async def _catchup_step(self):
        # Pull WAL batches until caught up (or diverged -> load snapshot -> confirm caught up)
        for _ in range(10):
            if self.pause_replication:
                return
            st = self.storage.get_replica_state()
            if st["role"] != "FOLLOWER" or not self.leader_url:
                return

            from_lsn = st["applied_lsn"] + 1
            last_log_term = st["last_log_term"]
            resp = await self.http_client.get(
                f"{self.leader_url}/internal/wal",
                params={"from_lsn": from_lsn, "last_log_term": last_log_term},
                timeout=2.0,
            )

            if resp.status_code == 409:
                body = resp.json()
                if body.get("error") == "DIVERGED":
                    logger.warning("WAL diverged from leader %s, fetching snapshot", self.leader_url)
                    snap_resp = await self.http_client.get(f"{self.leader_url}/internal/snapshot", timeout=5.0)
                    if snap_resp.status_code == 200:
                        snapshot = snap_resp.json()
                        async with self.write_lock:
                            # Double check still follower
                            if self.storage.get_replica_state()["role"] == "FOLLOWER":
                                self.storage.load_snapshot(snapshot)
                        # Continue loop to immediately notify leader that we are caught up
                        continue
                return

            if resp.status_code != 200:
                return

            data = resp.json()
            entries = data.get("entries", [])
            if not entries:
                # Leader has marked us IN_SYNC
                return

            async with self.write_lock:
                if self.storage.get_replica_state()["role"] != "FOLLOWER":
                    return
                for entry in entries:
                    try:
                        self.storage.apply_wal_entry(entry)
                    except StorageError as err:
                        logger.warning("Catchup apply error: %s", err.error_code)
                        return
            # Loop once more immediately so leader observes empty catchup and transitions to IN_SYNC


runtime: NodeRuntime | None = None


def get_runtime() -> NodeRuntime:
    assert runtime is not None
    return runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    runtime = NodeRuntime()
    runtime.http_client = httpx.AsyncClient()
    runtime._tasks = [
        asyncio.create_task(runtime.expiry_loop()),
        asyncio.create_task(runtime.catchup_loop()),
    ]
    logger.info("ShardNode %s (shard %d) started as FOLLOWER", runtime.node_id, runtime.shard_id)
    try:
        yield
    finally:
        for t in runtime._tasks:
            t.cancel()
        if runtime.http_client:
            await runtime.http_client.aclose()
        runtime.storage.close()


fastapi_app = FastAPI(title="TicketNode Shard Node", lifespan=lifespan)


@fastapi_app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": "BAD_REQUEST", "detail": str(exc)})


@fastapi_app.exception_handler(StorageError)
async def storage_exception_handler(request: Request, exc: StorageError):
    body: dict[str, Any] = {"error": exc.error_code, "detail": exc.detail}
    body.update(exc.extra)
    rt = get_runtime()
    return JSONResponse(status_code=exc.status_code, content=body, headers=rt.leader_headers())


def _check_leader_and_term(rt: NodeRuntime, x_term: str | None) -> dict[str, Any]:
    st = rt.storage.get_replica_state()
    if st["role"] != "LEADER":
        raise StorageError(409, "NOT_LEADER", "Node is not leader")
    if x_term is not None:
        try:
            req_term = int(x_term)
        except ValueError:
            raise StorageError(400, "BAD_REQUEST", "Invalid X-Term header")
        if req_term != st["current_term"]:
            raise StorageError(
                409,
                "STALE_TERM",
                f"Term mismatch: request {req_term} != leader {st['current_term']}",
            )
    return st


@fastapi_app.get("/internal/status")
async def internal_status():
    rt = get_runtime()
    st = rt.storage.get_replica_state()
    return {
        "node_id": rt.node_id,
        "shard_id": rt.shard_id,
        "role": st["role"],
        "current_term": st["current_term"],
        "applied_lsn": st["applied_lsn"],
        "last_log_term": st["last_log_term"],
        "follower_state": rt.follower_state,
        "replicated_lsn": rt.replicated_lsn,
        "leader_url": rt.leader_url,
    }


@fastapi_app.get("/internal/seats/{event_id}")
async def internal_seats(event_id: str):
    rt = get_runtime()
    # Read requests do NOT acquire write_lock (SQLite WAL mode)
    res = rt.storage.get_seats(event_id, now=now_ms())
    if res is None:
        return JSONResponse(status_code=404, content={"error": "EVENT_NOT_FOUND", "detail": f"Event {event_id} not found"})
    seats, as_of_lsn = res
    st = rt.storage.get_replica_state()
    return {
        "seats": seats,
        "served_by": "leader" if st["role"] == "LEADER" else "follower",
        "as_of_lsn": as_of_lsn,
    }


@fastapi_app.post("/internal/promote")
async def internal_promote(req: PromoteRequest):
    rt = get_runtime()
    async with rt.write_lock:
        rt.storage.set_role("LEADER", req.term)
        rt.peer_url = req.peer_url
        rt.leader_url = None
        rt.pause_replication = False
        rt.follower_state = "LAGGING"
        rt.replicated_lsn = 0
        st = rt.storage.get_replica_state()
        logger.info("Promoted to LEADER term=%d peer=%s applied_lsn=%d", req.term, req.peer_url, st["applied_lsn"])
        return {"status": "ok", "role": "LEADER", "current_term": st["current_term"], "applied_lsn": st["applied_lsn"]}


@fastapi_app.post("/internal/follow")
async def internal_follow(req: FollowRequest):
    rt = get_runtime()
    async with rt.write_lock:
        rt.storage.set_role("FOLLOWER", req.term)
        rt.leader_url = req.leader_url
        rt.peer_url = None
        st = rt.storage.get_replica_state()
        logger.info("Set to FOLLOWER term=%d leader=%s applied_lsn=%d", req.term, req.leader_url, st["applied_lsn"])
    rt.catchup_event.set()
    return {"status": "ok", "role": "FOLLOWER", "current_term": st["current_term"], "applied_lsn": st["applied_lsn"]}


@fastapi_app.post("/internal/hold")
async def internal_hold(
    req: HoldRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_term: str | None = Header(default=None, alias="X-Term"),
):
    if not idempotency_key:
        return JSONResponse(status_code=400, content={"error": "MISSING_IDEMPOTENCY_KEY"})

    rt = get_runtime()
    req_hash = compute_request_hash("hold", req.event_id, req.seat_id, req.user_id)

    async with rt.write_lock:
        _check_leader_and_term(rt, x_term)
        now = now_ms()

        existing = rt.storage.get_idempotency_record(req.event_id, req.user_id, idempotency_key, now=now)
        if existing is not None:
            if existing["request_hash"] != req_hash:
                return JSONResponse(
                    status_code=422,
                    content={"error": "IDEMPOTENCY_KEY_REUSED", "detail": "Idempotency key reused with different parameters"},
                    headers=rt.leader_headers(),
                )
            booking = rt.storage.get_booking(existing["booking_id"]) if existing["booking_id"] else None
            if booking is not None and (
                booking["status"] == "EXPIRED"
                or (booking["status"] == "HELD" and booking["expires_at"] <= now)
            ):
                return JSONResponse(
                    status_code=409,
                    content={"error": "HOLD_EXPIRED", "booking_id": existing["booking_id"]},
                    headers=rt.leader_headers(),
                )
            saved_body = json.loads(existing["response_body"])
            return JSONResponse(
                status_code=existing["status_code"],
                content=saved_body,
                headers=rt.leader_headers({"Idempotent-Replay": "true"}),
            )

        wal_entry, response_body = rt.storage.execute_hold(
            event_id=req.event_id,
            seat_id=req.seat_id,
            user_id=req.user_id,
            idem_key=idempotency_key,
            request_hash=req_hash,
            ttl_ms=rt.hold_ttl_ms,
            now=now,
        )

        replicated = False
        if rt.follower_state == "IN_SYNC" and rt.peer_url:
            ok, rep_lsn = await rt.replicate_entry(wal_entry)
            if ok:
                replicated = True
                rt.replicated_lsn = max(rt.replicated_lsn, rep_lsn or wal_entry["lsn"])
                response_body["replicated"] = True
                rt.storage.mark_idempotency_replicated(
                    req.event_id, req.user_id, idempotency_key, response_override=response_body
                )
            else:
                rt.follower_state = "LAGGING"
                response_body["replicated"] = False
        else:
            response_body["replicated"] = False

        return JSONResponse(status_code=201, content=response_body, headers=rt.leader_headers())


@fastapi_app.post("/internal/confirm")
async def internal_confirm(
    req: ConfirmRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_term: str | None = Header(default=None, alias="X-Term"),
):
    if not idempotency_key:
        return JSONResponse(status_code=400, content={"error": "MISSING_IDEMPOTENCY_KEY"})

    rt = get_runtime()
    req_hash = compute_request_hash("confirm", req.event_id, req.booking_id, req.user_id)

    async with rt.write_lock:
        st = _check_leader_and_term(rt, x_term)
        now = now_ms()

        existing = rt.storage.get_idempotency_record(req.event_id, req.user_id, idempotency_key, now=now)
        if existing is not None:
            if existing["request_hash"] != req_hash:
                return JSONResponse(
                    status_code=422,
                    content={"error": "IDEMPOTENCY_KEY_REUSED", "detail": "Idempotency key reused with different parameters"},
                    headers=rt.leader_headers(),
                )

            # Rule for returning saved confirm response:
            if existing["replicated"] == 1 or existing["lsn"] <= rt.replicated_lsn:
                if existing["replicated"] == 0:
                    rt.storage.mark_idempotency_replicated(req.event_id, req.user_id, idempotency_key)
                saved_body = json.loads(existing["response_body"])
                return JSONResponse(
                    status_code=existing["status_code"],
                    content=saved_body,
                    headers=rt.leader_headers({"Idempotent-Replay": "true"}),
                )

            # Record was committed locally but not yet confirmed replicated on Follower.
            # Retry replicating the exact WAL entry with its original LSN.
            wal_entry = rt.storage.get_wal_entry(existing["lsn"])
            if wal_entry and rt.peer_url:
                ok, rep_lsn = await rt.replicate_entry(wal_entry)
                if ok:
                    rt.replicated_lsn = max(rt.replicated_lsn, rep_lsn or wal_entry["lsn"])
                    rt.storage.mark_idempotency_replicated(req.event_id, req.user_id, idempotency_key)
                    if rt.replicated_lsn >= st["applied_lsn"]:
                        rt.follower_state = "IN_SYNC"
                    saved_body = json.loads(existing["response_body"])
                    return JSONResponse(
                        status_code=existing["status_code"],
                        content=saved_body,
                        headers=rt.leader_headers({"Idempotent-Replay": "true"}),
                    )
            return JSONResponse(
                status_code=503,
                content={"error": "REPLICA_UNAVAILABLE", "detail": "Confirm not yet replicated to follower"},
                headers=rt.leader_headers(),
            )

        # New confirm operation: reject immediately if shard is not IN_SYNC
        if rt.follower_state != "IN_SYNC" or not rt.peer_url:
            return JSONResponse(
                status_code=503,
                content={"error": "REPLICA_UNAVAILABLE", "detail": "Synchronous replica is not available"},
                headers=rt.leader_headers(),
            )

        wal_entry, response_body = rt.storage.execute_confirm(
            event_id=req.event_id,
            booking_id=req.booking_id,
            user_id=req.user_id,
            idem_key=idempotency_key,
            request_hash=req_hash,
            now=now,
        )

        ok, rep_lsn = await rt.replicate_entry(wal_entry)
        if ok:
            rt.replicated_lsn = max(rt.replicated_lsn, rep_lsn or wal_entry["lsn"])
            rt.storage.mark_idempotency_replicated(req.event_id, req.user_id, idempotency_key)
            return JSONResponse(status_code=200, content=response_body, headers=rt.leader_headers())

        rt.follower_state = "LAGGING"
        return JSONResponse(
            status_code=503,
            content={"error": "REPLICA_UNAVAILABLE", "detail": "Failed to replicate confirm to follower"},
            headers=rt.leader_headers(),
        )


@fastapi_app.post("/internal/replicate")
async def internal_replicate(req: ReplicateRequest):
    rt = get_runtime()
    if rt.pause_replication:
        # Hold longer than leader's 1s replicate timeout so leader observes timeout and transitions to LAGGING
        await asyncio.sleep(rt.replicate_timeout + 0.5)
        return JSONResponse(status_code=503, content={"error": "REPLICATION_PAUSED"})

    async with rt.write_lock:
        try:
            status, applied_lsn = rt.storage.apply_wal_entry(req.model_dump())
        except StorageError as err:
            if err.error_code == "GAP":
                rt.catchup_event.set()
            body = {"error": err.error_code, "detail": err.detail}
            body.update(err.extra)
            return JSONResponse(status_code=err.status_code, content=body)

        headers: dict[str, str] = {}
        if is_demo_faults_enabled() and rt.drop_replicate_ack_count > 0:
            rt.drop_replicate_ack_count -= 1
            headers["X-Internal-Drop-Ack"] = "1"

        return JSONResponse(
            status_code=200,
            content={"status": status, "applied_lsn": applied_lsn},
            headers=headers,
        )


@fastapi_app.get("/internal/wal")
async def internal_wal(
    from_lsn: int = Query(..., ge=1),
    last_log_term: int = Query(0, ge=0),
):
    rt = get_runtime()
    async with rt.write_lock:
        st = rt.storage.get_replica_state()
        if st["role"] != "LEADER":
            return JSONResponse(status_code=409, content={"error": "NOT_LEADER"})

        entries = rt.storage.get_wal_since(from_lsn=from_lsn, last_log_term=last_log_term)
        if not entries and (from_lsn - 1) == st["applied_lsn"]:
            # Follower has caught up completely
            rt.replicated_lsn = st["applied_lsn"]
            rt.storage.mark_replicated_up_to(st["applied_lsn"])
            rt.follower_state = "IN_SYNC"
            logger.info("Follower caught up to lsn=%d; shard is now IN_SYNC", st["applied_lsn"])

        return {
            "entries": entries,
            "leader_term": st["current_term"],
            "leader_lsn": st["applied_lsn"],
        }


@fastapi_app.get("/internal/snapshot")
async def internal_snapshot():
    rt = get_runtime()
    async with rt.write_lock:
        st = rt.storage.get_replica_state()
        if st["role"] != "LEADER":
            return JSONResponse(status_code=409, content={"error": "NOT_LEADER"})
        return rt.storage.create_snapshot()


# --- Debug / Fault-Injection Endpoints (DEMO_FAULTS=1 only) ---

def _require_demo_faults():
    if not is_demo_faults_enabled():
        raise StorageError(404, "DEBUG_DISABLED", "DEMO_FAULTS is not enabled")


@fastapi_app.post("/internal/debug/pause_replication")
async def debug_pause_replication(req: PauseRequest):
    _require_demo_faults()
    rt = get_runtime()
    rt.pause_replication = req.paused
    if not req.paused:
        rt.catchup_event.set()
    return {"status": "ok", "paused": rt.pause_replication}


@fastapi_app.post("/internal/debug/drop_replicate_ack")
async def debug_drop_replicate_ack(req: DropAckRequest | None = None):
    _require_demo_faults()
    rt = get_runtime()
    count = req.count if req is not None else 1
    rt.drop_replicate_ack_count = count
    return {"status": "ok", "count": rt.drop_replicate_ack_count}


@fastapi_app.post("/internal/debug/pause_expiry")
async def debug_pause_expiry(req: PauseRequest):
    _require_demo_faults()
    rt = get_runtime()
    rt.pause_expiry = req.paused
    return {"status": "ok", "paused": rt.pause_expiry}


@fastapi_app.post("/internal/debug/run_expiry")
async def debug_run_expiry(req: RunExpiryRequest | None = None):
    _require_demo_faults()
    rt = get_runtime()
    booking_id = req.booking_id if req is not None else None
    expired_count = await rt.run_expiry_once(booking_id=booking_id)
    return {"status": "ok", "expired_count": expired_count}


app = DropResponseMiddleware(fastapi_app, allow_request_header=False)
