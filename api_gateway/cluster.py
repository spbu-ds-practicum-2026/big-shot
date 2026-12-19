import asyncio
import logging
from typing import Any

import httpx

logger = logging.getLogger("api-gateway.cluster")


class ShardController:
    def __init__(
        self,
        shard_id: int,
        nodes: list[str],
        poll_interval: float = 1.0,
        failover_threshold: int = 3,
    ):
        self.shard_id = shard_id
        self.nodes = [n.rstrip("/") for n in nodes]
        self.poll_interval = poll_interval
        self.failover_threshold = failover_threshold

        self.leader_url: str | None = None
        self.follower_url: str | None = None
        self.term: int = 0
        self.mode: str = "INIT"  # INIT, IN_SYNC, LAGGING, SWITCHING, UNAVAILABLE
        self.replicated_lsn: int = 0
        self.leader_conn_errors: int = 0
        self.follower_was_down: bool = False

        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def start(self):
        # Disable keep-alive reuse so stopped containers are detected immediately
        self._client = httpx.AsyncClient(limits=httpx.Limits(max_keepalive_connections=0))
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._client:
            await self._client.aclose()

    def snapshot_info(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "leader_url": self.leader_url,
            "follower_url": self.follower_url,
            "term": self.term,
            "mode": self.mode,
            "replicated_lsn": self.replicated_lsn,
            "leader_conn_errors": self.leader_conn_errors,
        }

    def update_from_leader_headers(self, headers: httpx.Headers):
        f_state = headers.get("x-follower-state")
        if f_state in ("IN_SYNC", "LAGGING") and self.mode not in ("SWITCHING", "INIT"):
            self.mode = f_state
        rep_lsn = headers.get("x-replicated-lsn")
        if rep_lsn is not None:
            try:
                val = int(rep_lsn)
                if val > self.replicated_lsn:
                    self.replicated_lsn = val
            except ValueError:
                pass

    async def _get_status(self, url: str, timeout: float = 0.8) -> tuple[dict[str, Any] | None, str | None]:
        """Returns (status_dict, error_kind) where error_kind is 'connect', 'timeout', 'http', or None."""
        assert self._client is not None
        try:
            resp = await asyncio.wait_for(
                self._client.get(
                    f"{url}/internal/status",
                    timeout=httpx.Timeout(timeout, connect=timeout),
                    headers={"Connection": "close"},
                ),
                timeout=timeout + 0.2,
            )
            if resp.status_code == 200:
                return resp.json(), None
            return None, "http"
        except httpx.ReadTimeout:
            # TCP connected, server accepted connection but did not respond in time
            return None, "timeout"
        except (
            httpx.ConnectTimeout,
            httpx.ConnectError,
            httpx.NetworkError,
            asyncio.TimeoutError,
            OSError,
        ):
            # Port closed, container stopped, or DNS resolution failed/stalled
            return None, "connect"
        except Exception:
            return None, "connect"

    async def _send_promote(self, url: str, term: int, peer_url: str | None) -> bool:
        assert self._client is not None
        try:
            resp = await self._client.post(
                f"{url}/internal/promote",
                json={"term": term, "peer_url": peer_url},
                timeout=1.5,
            )
            return resp.status_code == 200
        except Exception as exc:
            logger.warning("Shard %d promote %s failed: %s", self.shard_id, url, exc)
            return False

    async def _send_follow(self, url: str, term: int, leader_url: str) -> bool:
        assert self._client is not None
        try:
            resp = await self._client.post(
                f"{url}/internal/follow",
                json={"term": term, "leader_url": leader_url},
                timeout=1.5,
            )
            return resp.status_code == 200
        except Exception as exc:
            logger.warning("Shard %d follow %s failed: %s", self.shard_id, url, exc)
            return False

    async def initialize(self):
        """Discover node states on Gateway startup or full cluster restart."""
        async with self._lock:
            statuses: dict[str, dict[str, Any]] = {}
            for _ in range(12):
                for u in self.nodes:
                    if u not in statuses:
                        st, _ = await self._get_status(u, timeout=0.6)
                        if st is not None:
                            statuses[u] = st
                if len(statuses) == len(self.nodes):
                    break
                await asyncio.sleep(0.5)

            if not statuses:
                self.mode = "UNAVAILABLE"
                logger.warning("Shard %d: no nodes reachable during init", self.shard_id)
                return

            # Case 1: API Gateway restarted while cluster is already running (exactly one LEADER)
            leaders = [u for u, s in statuses.items() if s["role"] == "LEADER"]
            if len(leaders) == 1:
                leader = leaders[0]
                follower = next((u for u in self.nodes if u != leader), None)
                ls = statuses[leader]
                self.leader_url = leader
                self.follower_url = follower
                self.term = ls["current_term"]
                self.mode = ls.get("follower_state", "LAGGING")
                self.replicated_lsn = ls.get("replicated_lsn", 0)
                self.leader_conn_errors = 0
                self.follower_was_down = follower not in statuses
                logger.info(
                    "Shard %d recovered existing leader %s (term=%d, mode=%s)",
                    self.shard_id,
                    leader,
                    self.term,
                    self.mode,
                )
                if follower and follower in statuses:
                    fs = statuses[follower]
                    if fs["current_term"] < self.term or fs.get("leader_url") != leader:
                        await self._send_follow(follower, self.term, leader)
                return

            # Case 2: Both nodes are FOLLOWER (fresh start or full cluster restart) or single node alive
            if len(statuses) == 2:
                n0, n1 = self.nodes[0], self.nodes[1]
                s0, s1 = statuses[n0], statuses[n1]
                if (
                    s0["current_term"] == 0
                    and s1["current_term"] == 0
                    and s0["applied_lsn"] == 0
                    and s1["applied_lsn"] == 0
                ):
                    chosen, other = n0, n1
                    new_term = 1
                else:
                    k0 = (s0.get("last_log_term", 0), s0.get("applied_lsn", 0))
                    k1 = (s1.get("last_log_term", 0), s1.get("applied_lsn", 0))
                    if k1 > k0:
                        chosen, other = n1, n0
                    else:
                        chosen, other = n0, n1
                    new_term = max(s0["current_term"], s1["current_term"]) + 1

                if await self._send_promote(chosen, new_term, other):
                    self.leader_url = chosen
                    self.follower_url = other
                    self.term = new_term
                    self.mode = "LAGGING"
                    self.replicated_lsn = 0
                    self.leader_conn_errors = 0
                    self.follower_was_down = False
                    await self._send_follow(other, new_term, chosen)
                    logger.info(
                        "Shard %d initialized: leader=%s follower=%s term=%d",
                        self.shard_id,
                        chosen,
                        other,
                        new_term,
                    )
            else:
                only = next(iter(statuses.keys()))
                other = next((u for u in self.nodes if u != only), None)
                s = statuses[only]
                new_term = max(self.term, s["current_term"]) + 1
                if await self._send_promote(only, new_term, other):
                    self.leader_url = only
                    self.follower_url = other
                    self.term = new_term
                    self.mode = "LAGGING"
                    self.replicated_lsn = 0
                    self.leader_conn_errors = 0
                    self.follower_was_down = True
                    logger.info(
                        "Shard %d initialized with single node: leader=%s term=%d",
                        self.shard_id,
                        only,
                        new_term,
                    )

    async def refresh_now(self):
        await self._poll_once()

    async def _try_failover(self):
        self.mode = "SWITCHING"
        if not self.follower_url:
            self.mode = "UNAVAILABLE"
            return

        f_status, f_err = await self._get_status(self.follower_url, timeout=0.8)
        if f_status is None:
            logger.warning("Shard %d failover blocked: follower %s unreachable (%s)", self.shard_id, self.follower_url, f_err)
            return

        if f_status["applied_lsn"] < self.replicated_lsn:
            logger.warning(
                "Shard %d failover blocked: follower applied_lsn=%d < replicated_lsn=%d",
                self.shard_id,
                f_status["applied_lsn"],
                self.replicated_lsn,
            )
            return

        new_term = max(self.term, f_status["current_term"]) + 1
        old_leader = self.leader_url
        if await self._send_promote(self.follower_url, new_term, old_leader):
            logger.info(
                "Shard %d FAILOVER complete: new leader=%s (term=%d), old leader=%s",
                self.shard_id,
                self.follower_url,
                new_term,
                old_leader,
            )
            self.leader_url = self.follower_url
            self.follower_url = old_leader
            self.term = new_term
            self.mode = "LAGGING"
            self.leader_conn_errors = 0
            self.follower_was_down = True
            self.replicated_lsn = max(self.replicated_lsn, f_status["applied_lsn"])

    async def _poll_once(self):
        if self.mode in ("INIT", "UNAVAILABLE") or self.leader_url is None:
            await self.initialize()
            return

        async with self._lock:
            if self.mode == "SWITCHING":
                await self._try_failover()
                return

            assert self.leader_url is not None
            l_status, l_err = await self._get_status(self.leader_url, timeout=0.8)

            if l_err == "connect":
                self.leader_conn_errors += 1
                logger.warning(
                    "Shard %d leader %s connect error (%d/%d)",
                    self.shard_id,
                    self.leader_url,
                    self.leader_conn_errors,
                    self.failover_threshold,
                )
                if self.leader_conn_errors >= self.failover_threshold:
                    await self._try_failover()
                return
            elif l_err == "timeout":
                # Per spec: timeout without connection error does NOT trigger failover
                logger.warning("Shard %d leader %s status timeout (no failover)", self.shard_id, self.leader_url)
                return
            elif l_status is not None:
                self.leader_conn_errors = 0
                if l_status["role"] != "LEADER":
                    logger.info("Shard %d leader %s restarted as FOLLOWER; re-initializing", self.shard_id, self.leader_url)
                    self.mode = "INIT"
                    self.leader_url = None
                    return

                self.term = l_status["current_term"]
                self.mode = l_status.get("follower_state", "LAGGING")
                self.replicated_lsn = max(self.replicated_lsn, l_status.get("replicated_lsn", 0))

            if self.follower_url:
                f_status, f_err = await self._get_status(self.follower_url, timeout=0.8)
                if f_status is None:
                    self.follower_was_down = True
                else:
                    needs_follow = (
                        self.follower_was_down
                        or f_status["role"] != "FOLLOWER"
                        or f_status["current_term"] < self.term
                        or f_status.get("leader_url") != self.leader_url
                    )
                    if needs_follow and self.leader_url:
                        ok = await self._send_follow(self.follower_url, self.term, self.leader_url)
                        if ok:
                            self.follower_was_down = False
                            logger.info(
                                "Shard %d instructed follower %s to follow %s (term=%d)",
                                self.shard_id,
                                self.follower_url,
                                self.leader_url,
                                self.term,
                            )

    async def _run(self):
        await self.initialize()
        while True:
            try:
                await asyncio.sleep(self.poll_interval)
                await self._poll_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Shard %d poll loop error: %s", self.shard_id, exc)
