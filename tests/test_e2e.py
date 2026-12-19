"""End-to-end integration tests T1-T10 matching docs/testplan.md.

Run against Docker Compose environment:
    pytest tests/test_e2e.py -v -s
"""

import asyncio
import time
import uuid

import httpx
import pytest

from tests.conftest import (
    GATEWAY_URL,
    compose_up,
    container_name,
    docker_cmd,
    host_url,
    read_sqlite_tables,
    wait_cluster_in_sync,
    wait_failover,
    wait_shard_mode,
)


def _key(prefix: str = "k") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def test_t1_sharding_and_seat_isolation(fresh_cluster):
    r1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t1")},
    )
    assert r1.status_code == 201

    r_seats = httpx.get(f"{GATEWAY_URL}/api/v1/events/event_4/seats")
    assert r_seats.status_code == 200
    a1_e4 = next(s for s in r_seats.json()["seats"] if s["seat_id"] == "A1")
    assert a1_e4["status"] == "FREE"

    r2 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_4", "seat_id": "A1", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t1")},
    )
    assert r2.status_code == 201

    for node in ("shard0-n1", "shard0-n2"):
        db = read_sqlite_tables(node)
        assert [e["event_id"] for e in db["events"]] == ["event_1"]
    for node in ("shard1-n1", "shard1-n2"):
        db = read_sqlite_tables(node)
        assert [e["event_id"] for e in db["events"]] == ["event_4"]


def test_t2_concurrent_hold_same_seat(fresh_cluster):
    n = 20

    async def run():
        async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10.0) as client:
            tasks = [
                client.post(
                    "/api/v1/bookings/hold",
                    json={"event_id": "event_1", "seat_id": "A1", "user_id": f"user_{i}"},
                    headers={"Idempotency-Key": _key(f"t2-{i}")},
                )
                for i in range(n)
            ]
            return await asyncio.gather(*tasks)

    responses = asyncio.run(run())
    codes = [r.status_code for r in responses]
    assert codes.count(201) == 1
    assert codes.count(409) == n - 1

    winner = next(r.json() for r in responses if r.status_code == 201)
    db0 = read_sqlite_tables("shard0-n1")
    db1 = read_sqlite_tables("shard0-n2")
    assert db0["bookings"] == db1["bookings"]
    assert len(db0["bookings"]) == 1
    assert db0["bookings"][0]["booking_id"] == winner["booking_id"]
    assert db0["bookings"][0]["status"] == "HELD"


def test_t3_idempotency_and_retries(fresh_cluster):
    # 1. Hold with dropped response -> retry
    k1 = _key("t3-k1")
    with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError)):
        httpx.post(
            f"{GATEWAY_URL}/api/v1/bookings/hold",
            json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
            headers={"Idempotency-Key": k1, "X-Debug-Drop-Response": "true"},
        )
    r1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": k1},
    )
    assert r1.status_code == 201
    assert r1.headers.get("Idempotent-Replay") == "true"

    # 2. M=5 parallel holds with same key k2
    k2 = _key("t3-k2")

    async def parallel_same_key():
        async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10.0) as client:
            return await asyncio.gather(
                *[
                    client.post(
                        "/api/v1/bookings/hold",
                        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_A"},
                        headers={"Idempotency-Key": k2},
                    )
                    for _ in range(5)
                ]
            )

    res_m = asyncio.run(parallel_same_key())
    assert all(r.status_code == 201 for r in res_m)
    assert len({r.json()["booking_id"] for r in res_m}) == 1

    # 3. Drop response + restart api-gateway -> retry
    k3 = _key("t3-k3")
    with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError)):
        httpx.post(
            f"{GATEWAY_URL}/api/v1/bookings/hold",
            json={"event_id": "event_1", "seat_id": "A3", "user_id": "user_A"},
            headers={"Idempotency-Key": k3, "X-Debug-Drop-Response": "true"},
        )
    docker_cmd("restart", "api-gateway")
    wait_cluster_in_sync()
    r3 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A3", "user_id": "user_A"},
        headers={"Idempotency-Key": k3},
    )
    assert r3.status_code == 201
    assert r3.headers.get("Idempotent-Replay") == "true"

    # 4. Reuse k1 on A4 -> 422
    r4 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A4", "user_id": "user_A"},
        headers={"Idempotency-Key": k1},
    )
    assert r4.status_code == 422
    assert r4.json()["error"] == "IDEMPOTENCY_KEY_REUSED"

    # 5. Reuse k1 on event_4 -> 201 (different event_id)
    r5 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_4", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": k1},
    )
    assert r5.status_code == 201

    # 6. Wait for A1 TTL expiry (> 12s) and repeat hold with k1 -> 409 HOLD_EXPIRED
    time.sleep(13.0)
    r6 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": k1},
    )
    assert r6.status_code == 409
    assert r6.json()["error"] == "HOLD_EXPIRED"


def test_t4_ttl_expiry_takeover_and_failover(fresh_cluster):
    # 1. Hold A1 without confirm -> expires after 13s
    r1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t4-1")},
    )
    assert r1.status_code == 201
    time.sleep(13.5)
    for node in ("shard0-n1", "shard0-n2"):
        a1 = next(s for s in read_sqlite_tables(node)["seats"] if s["seat_id"] == "A1")
        assert a1["status"] == "FREE"

    # 2. Hold A2 -> expire -> user_B holds A2 -> user_A late confirm + run_expiry(booking_A)
    r2a = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t4-2a")},
    )
    bid_a = r2a.json()["booking_id"]
    time.sleep(13.0)
    r2b = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t4-2b")},
    )
    assert r2b.status_code == 201
    exp_b = r2b.json()["expires_at"]

    r_late = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid_a, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t4-2c")},
    )
    assert r_late.status_code == 409
    assert r_late.json()["error"] == "HOLD_EXPIRED"

    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    leader_host = host_url(st["leader_url"])
    httpx.post(f"{leader_host}/internal/debug/run_expiry", json={"booking_id": bid_a}).raise_for_status()
    a2_db = next(s for s in read_sqlite_tables(container_name(st["leader_url"]))["seats"] if s["seat_id"] == "A2")
    assert a2_db["status"] == "HELD"
    assert a2_db["hold_expires_at"] == exp_b

    # 3. Pause expiry -> hold A3 -> wait 13s -> verify still HELD in DB -> user_B takes over A3
    httpx.post(f"{leader_host}/internal/debug/pause_expiry", json={"paused": True}).raise_for_status()
    r3a = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A3", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t4-3a")},
    )
    bid_3a = r3a.json()["booking_id"]
    time.sleep(13.0)
    b3a_row = next(b for b in read_sqlite_tables(container_name(st["leader_url"]))["bookings"] if b["booking_id"] == bid_3a)
    assert b3a_row["status"] == "HELD"

    r3b = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A3", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t4-3b")},
    )
    assert r3b.status_code == 201
    httpx.post(f"{leader_host}/internal/debug/pause_expiry", json={"paused": False}).raise_for_status()
    assert read_sqlite_tables("shard0-n1")["seats"] == read_sqlite_tables("shard0-n2")["seats"]
    assert read_sqlite_tables("shard0-n1")["bookings"] == read_sqlite_tables("shard0-n2")["bookings"]

    # 4. Hold A4 -> stop Leader after 2s -> Failover -> A4 stays HELD until expires_at, then FREE
    r4 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A4", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t4-4")},
    )
    assert r4.status_code == 201
    t_hold = time.time()
    time.sleep(2.0)
    docker_cmd("stop", container_name(st["leader_url"]))
    wait_failover("shard_0", st["term"])

    def _get_seats_with_retry(event_id: str, timeout: float = 10.0) -> list[dict]:
        deadline = time.time() + timeout
        last_error: str | None = None
        while time.time() < deadline:
            try:
                r = httpx.get(f"{GATEWAY_URL}/api/v1/events/{event_id}/seats", timeout=2.0)
                if r.status_code == 200:
                    body = r.json()
                    if isinstance(body, dict) and "seats" in body:
                        return body["seats"]
                last_error = f"status={r.status_code} body={r.text[:200]}"
            except Exception as exc:
                last_error = str(exc)
            time.sleep(0.4)
        raise AssertionError(f"Could not read seats for {event_id}: {last_error}")

    # Before 12s -> HELD
    seats_mid = _get_seats_with_retry("event_1")
    assert next(s for s in seats_mid if s["seat_id"] == "A4")["status"] == "HELD"

    # After 13s -> FREE
    remaining = max(0.0, 13.5 - (time.time() - t_hold))
    time.sleep(remaining)
    seats_after = _get_seats_with_retry("event_1")
    assert next(s for s in seats_after if s["seat_id"] == "A4")["status"] == "FREE"


def test_t5_follower_stop_catchup_and_drop_ack(fresh_cluster):
    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    follower_c = container_name(st["follower_url"])
    follower_h = host_url(st["follower_url"])

    # 1. Stop Follower -> hold works (replicated=false), confirm -> 503, reads from leader
    docker_cmd("stop", follower_c)
    r_hold = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t5-1")},
    )
    assert r_hold.status_code == 201
    assert r_hold.json()["replicated"] is False
    bid1 = r_hold.json()["booking_id"]

    r_conf = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid1, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t5-c1")},
    )
    assert r_conf.status_code == 503
    assert r_conf.json()["error"] == "REPLICA_UNAVAILABLE"

    r_seats = httpx.get(f"{GATEWAY_URL}/api/v1/events/event_1/seats")
    assert r_seats.json()["served_by"] == "leader"

    # 2. Start Follower -> catches up -> confirm succeeds
    docker_cmd("start", follower_c)
    wait_shard_mode("shard_0", "IN_SYNC")
    r_conf_ok = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid1, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t5-c1-ok")},
    )
    assert r_conf_ok.status_code == 200
    assert r_conf_ok.json()["status"] == "BOOKED"

    # 3. Hold A2 -> drop_replicate_ack -> confirm -> 503 -> immediate retry with same key -> 200 BOOKED
    r_h2 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t5-h2")},
    )
    bid2 = r_h2.json()["booking_id"]
    httpx.post(f"{follower_h}/internal/debug/drop_replicate_ack", json={"count": 1}).raise_for_status()

    c2 = _key("t5-c2")
    r_c2_fail = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_A"},
        headers={"Idempotency-Key": c2},
    )
    assert r_c2_fail.status_code == 503

    r_c2_retry = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_A"},
        headers={"Idempotency-Key": c2},
    )
    assert r_c2_retry.status_code == 200
    assert r_c2_retry.json()["status"] == "BOOKED"


def test_t6_e2e_ticket_durability_on_leader_failover(fresh_cluster):
    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    leader_c = container_name(st["leader_url"])

    # 1. Hold A1 + confirm with dropped response
    r_h = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t6-h1")},
    )
    bid1 = r_h.json()["booking_id"]
    c1 = _key("t6-c1")
    with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError)):
        httpx.post(
            f"{GATEWAY_URL}/api/v1/bookings/confirm",
            json={"event_id": "event_1", "booking_id": bid1, "user_id": "user_A"},
            headers={"Idempotency-Key": c1, "X-Debug-Drop-Response": "true"},
        )

    # 2-3. Stop Leader -> wait failover (term=2)
    docker_cmd("stop", leader_c)
    new_st = wait_failover("shard_0", st["term"], timeout=20.0)
    assert new_st["term"] == 2

    # 4. Retry confirm with c1 -> 200 BOOKED, Idempotent-Replay: true (even without follower)
    r_c1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid1, "user_id": "user_A"},
        headers={"Idempotency-Key": c1},
    )
    assert r_c1.status_code == 200
    assert r_c1.json()["status"] == "BOOKED"
    assert r_c1.headers.get("Idempotent-Replay") == "true"

    # 5. user_B tries to hold A1 -> 409 SEAT_TAKEN
    r_b1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t6-b1")},
    )
    assert r_b1.status_code == 409, f"Expected 409, got {r_b1.status_code}: {r_b1.text}"

    # 6. user_B holds A2 -> 201 (replicated=false), confirm A2 -> 503
    r_b2 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t6-b2")},
    )
    assert r_b2.status_code == 201
    assert r_b2.json()["replicated"] is False
    bid2 = r_b2.json()["booking_id"]

    r_b2_c = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t6-b2c")},
    )
    assert r_b2_c.status_code == 503

    # 7-8. Start old Leader -> catchup -> confirm A2 -> 200 BOOKED
    docker_cmd("start", leader_c)
    wait_shard_mode("shard_0", "IN_SYNC")
    r_b2_ok = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t6-b2c-ok")},
    )
    assert r_b2_ok.status_code == 200
    assert read_sqlite_tables("shard0-n1")["seats"] == read_sqlite_tables("shard0-n2")["seats"]


def test_t7_confirm_validation(fresh_cluster):
    r_h = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t7-h")},
    )
    bid = r_h.json()["booking_id"]
    c1 = _key("t7-c1")
    r_c1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid, "user_id": "user_A"},
        headers={"Idempotency-Key": c1},
    )
    assert r_c1.status_code == 200

    r_c1_rep = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid, "user_id": "user_A"},
        headers={"Idempotency-Key": c1},
    )
    assert r_c1_rep.status_code == 200
    assert r_c1_rep.headers.get("Idempotent-Replay") == "true"

    r_not_owner = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid, "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t7-no")},
    )
    assert r_not_owner.status_code == 403
    assert r_not_owner.json()["error"] == "NOT_OWNER"

    r_not_found = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": "b_nonexistent", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t7-nf")},
    )
    assert r_not_found.status_code == 404
    assert r_not_found.json()["error"] == "BOOKING_NOT_FOUND"

    r_taken = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t7-tk")},
    )
    assert r_taken.status_code == 409
    assert r_taken.json()["error"] == "SEAT_TAKEN"


def test_t8_stale_read_from_lagging_replica(fresh_cluster):
    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    follower_h = host_url(st["follower_url"])

    httpx.post(f"{follower_h}/internal/debug/pause_replication", json={"paused": True}).raise_for_status()
    try:
        r_h = httpx.post(
            f"{GATEWAY_URL}/api/v1/bookings/hold",
            json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
            headers={"Idempotency-Key": _key("t8-h")},
        )
        assert r_h.status_code == 201
        assert r_h.json()["replicated"] is False
        bid = r_h.json()["booking_id"]

        gw_seats = httpx.get(f"{GATEWAY_URL}/api/v1/events/event_1/seats").json()
        assert gw_seats["served_by"] == "leader"
        assert next(s for s in gw_seats["seats"] if s["seat_id"] == "A1")["status"] == "HELD"

        f_seats = httpx.get(f"{follower_h}/internal/seats/event_1").json()
        assert next(s for s in f_seats["seats"] if s["seat_id"] == "A1")["status"] == "FREE"

        r_b = httpx.post(
            f"{GATEWAY_URL}/api/v1/bookings/hold",
            json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_B"},
            headers={"Idempotency-Key": _key("t8-b")},
        )
        assert r_b.status_code == 409

        r_c = httpx.post(
            f"{GATEWAY_URL}/api/v1/bookings/confirm",
            json={"event_id": "event_1", "booking_id": bid, "user_id": "user_A"},
            headers={"Idempotency-Key": _key("t8-c")},
        )
        assert r_c.status_code == 503
    finally:
        httpx.post(f"{follower_h}/internal/debug/pause_replication", json={"paused": False})


def test_t9_divergence_local_confirm_and_drop_ack():
    compose_up(hold_ttl=30, demo_faults=1, clean_data=True)

    # --- 9a: unreplicated hold in LAGGING + WAL divergence -> snapshot ---
    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    leader_c = container_name(st["leader_url"])
    follower_h = host_url(st["follower_url"])

    httpx.post(f"{follower_h}/internal/debug/pause_replication", json={"paused": True}).raise_for_status()
    r_ha = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t9a-ha")},
    )
    assert r_ha.status_code == 201 and r_ha.json()["replicated"] is False
    bid_a = r_ha.json()["booking_id"]

    r_ca = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid_a, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t9a-ca")},
    )
    assert r_ca.status_code == 503

    docker_cmd("stop", leader_c)
    wait_failover("shard_0", st["term"])

    r_hb = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t9a-hb")},
    )
    assert r_hb.status_code == 201

    r_ca2 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid_a, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t9a-ca2")},
    )
    assert r_ca2.status_code == 503

    docker_cmd("start", leader_c)
    wait_shard_mode("shard_0", "IN_SYNC")
    assert read_sqlite_tables("shard0-n1")["seats"] == read_sqlite_tables("shard0-n2")["seats"]
    r_ca3 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid_a, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t9a-ca3")},
    )
    assert r_ca3.status_code == 404
    assert r_ca3.json()["error"] == "BOOKING_NOT_FOUND"

    # --- 9b: local confirm on Leader, Follower never got WAL -> Failover -> hold preserved -> IN_SYNC -> confirm succeeds ---
    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    leader_c = container_name(st["leader_url"])
    follower_h = host_url(st["follower_url"])

    r_h2 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t9b-h2")},
    )
    assert r_h2.status_code == 201 and r_h2.json()["replicated"] is True
    bid2 = r_h2.json()["booking_id"]

    httpx.post(f"{follower_h}/internal/debug/pause_replication", json={"paused": True}).raise_for_status()
    c2 = _key("t9b-c2")
    r_c2_fail = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_A"},
        headers={"Idempotency-Key": c2},
    )
    assert r_c2_fail.status_code == 503

    docker_cmd("stop", leader_c)
    wait_failover("shard_0", st["term"])

    a2_status = next(s for s in httpx.get(f"{GATEWAY_URL}/api/v1/events/event_1/seats").json()["seats"] if s["seat_id"] == "A2")["status"]
    assert a2_status == "HELD"
    assert httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t9b-hb")},
    ).status_code == 409
    assert httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_A"},
        headers={"Idempotency-Key": c2},
    ).status_code == 503

    docker_cmd("start", leader_c)
    wait_shard_mode("shard_0", "IN_SYNC")
    r_c2_ok = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid2, "user_id": "user_A"},
        headers={"Idempotency-Key": c2},
    )
    assert r_c2_ok.status_code == 200
    assert r_c2_ok.json()["status"] == "BOOKED"

    # --- 9c: Follower applied confirm, ack dropped -> Failover -> retry returns 200 BOOKED ---
    st = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    leader_c = container_name(st["leader_url"])
    follower_h = host_url(st["follower_url"])

    r_h3 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A3", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t9c-h3")},
    )
    bid3 = r_h3.json()["booking_id"]
    httpx.post(f"{follower_h}/internal/debug/drop_replicate_ack", json={"count": 1}).raise_for_status()
    c3 = _key("t9c-c3")
    r_c3_fail = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid3, "user_id": "user_A"},
        headers={"Idempotency-Key": c3},
    )
    assert r_c3_fail.status_code == 503

    docker_cmd("stop", leader_c)
    wait_failover("shard_0", st["term"])

    r_c3_ok = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid3, "user_id": "user_A"},
        headers={"Idempotency-Key": c3},
    )
    assert r_c3_ok.status_code == 200
    assert r_c3_ok.json()["status"] == "BOOKED"
    assert r_c3_ok.headers.get("Idempotent-Replay") == "true"

    r_h3_b = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A3", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t9c-hb")},
    )
    assert r_h3_b.status_code == 409


def test_t10_shard_isolation_gateway_boundary_and_full_restart(fresh_cluster):
    # Book a ticket on Shard 0 first
    r_h0 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A1", "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t10-h0")},
    )
    bid0 = r_h0.json()["booking_id"]
    assert httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_1", "booking_id": bid0, "user_id": "user_A"},
        headers={"Idempotency-Key": _key("t10-c0")},
    ).status_code == 200

    # 1. Kill Shard 0 Leader (instant fail-stop) -> Shard 1 continues uninterrupted, Shard 0 returns 503 SHARD_UNAVAILABLE
    st0 = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status").json()["shard_0"]
    leader0_c = container_name(st0["leader_url"])
    docker_cmd("kill", leader0_c)

    # Shard 1 works without delay
    r_h1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_4", "seat_id": "A1", "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t10-h1")},
    )
    assert r_h1.status_code == 201
    r_c1 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/confirm",
        json={"event_id": "event_4", "booking_id": r_h1.json()["booking_id"], "user_id": "user_B"},
        headers={"Idempotency-Key": _key("t10-c1")},
    )
    assert r_c1.status_code == 200

    # Shard 0 fails fast (<= 3.5s) with 503 SHARD_UNAVAILABLE and Retry-After: 5
    t_start = time.time()
    r_s0 = httpx.post(
        f"{GATEWAY_URL}/api/v1/bookings/hold",
        json={"event_id": "event_1", "seat_id": "A2", "user_id": "user_C"},
        headers={"Idempotency-Key": _key("t10-s0")},
    )
    assert time.time() - t_start <= 3.5
    assert r_s0.status_code == 503, f"Expected 503, got {r_s0.status_code}: {r_s0.text}"
    assert r_s0.json()["error"] == "SHARD_UNAVAILABLE"
    assert r_s0.headers.get("Retry-After") == "5"

    wait_failover("shard_0", st0["term"], timeout=20.0)
    docker_cmd("start", leader0_c)
    st_before_restart = wait_cluster_in_sync()

    # 2. Stop api-gateway -> connection refused; start -> routes restored
    docker_cmd("stop", "api-gateway")
    time.sleep(0.5)
    with httpx.Client(trust_env=False, timeout=2.0) as direct_client:
        with pytest.raises((httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectTimeout)):
            resp = direct_client.get(f"{GATEWAY_URL}/api/v1/events")
            raise AssertionError(f"Expected connection failure, got {resp.status_code}: {resp.text}")
    docker_cmd("start", "api-gateway")
    wait_cluster_in_sync()

    # 3. Full cluster restart -> monotonic term > previous, tickets preserved
    prev_term_0 = st_before_restart["shard_0"]["term"]
    prev_term_1 = st_before_restart["shard_1"]["term"]
    docker_cmd("compose", "restart")
    st_after = wait_cluster_in_sync(timeout=25.0)
    assert st_after["shard_0"]["term"] > prev_term_0
    assert st_after["shard_1"]["term"] > prev_term_1

    e1_a1 = next(s for s in httpx.get(f"{GATEWAY_URL}/api/v1/events/event_1/seats").json()["seats"] if s["seat_id"] == "A1")
    e4_a1 = next(s for s in httpx.get(f"{GATEWAY_URL}/api/v1/events/event_4/seats").json()["seats"] if s["seat_id"] == "A1")
    assert e1_a1["status"] == "BOOKED"
    assert e4_a1["status"] == "BOOKED"
