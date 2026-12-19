#!/usr/bin/env python3
"""CLI demo client for TicketNode (docs/testplan.md section 3).

Scenarios:
  1. concurrency  - N parallel hold requests on the same seat (expect 1x 201, (N-1)x 409)
  2. retry        - hold with X-Debug-Drop-Response: true, then retry with same Idempotency-Key
  3. failover     - hold -> confirm with dropped response -> docker stop Leader ->
                    wait failover -> retry confirm (200 BOOKED) -> another user hold (409 SEAT_TAKEN)
"""

import argparse
import asyncio
import subprocess
import sys
import uuid
from collections import Counter

import httpx


def _container_name_from_url(url: str) -> str:
    # e.g. "http://shard0-n1:8000" -> "shard0-n1"
    host_port = url.replace("http://", "").replace("https://", "").split("/")[0]
    return host_port.split(":")[0]


async def fetch_events(client: httpx.AsyncClient, base_url: str) -> list[dict]:
    resp = await client.get(f"{base_url}/api/v1/events", timeout=5.0)
    resp.raise_for_status()
    return resp.json()


async def scenario_concurrency(base_url: str, event_id: str, seat_id: str, concurrency: int):
    print(f"\n=== [1] Конкурентное бронирование ({event_id}/{seat_id}, N={concurrency}) ===")
    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        async def do_hold(i: int):
            resp = await client.post(
                "/api/v1/bookings/hold",
                json={"event_id": event_id, "seat_id": seat_id, "user_id": f"user_{i}"},
                headers={"Idempotency-Key": f"demo-conc-{uuid.uuid4().hex[:8]}"},
            )
            return resp.status_code, resp.json()

        results = await asyncio.gather(*(do_hold(i) for i in range(concurrency)))

    counts = Counter(code for code, _ in results)
    winners = [(code, body) for code, body in results if code == 201]
    print(f"Сводка кодов ответов: {dict(counts)}")
    if winners:
        w = winners[0][1]
        print(f"Победитель: user_id={w['user_id']}, booking_id={w['booking_id']}, replicated={w.get('replicated')}")
    assert counts[201] == 1, f"Ожидался ровно 1 ответ 201, получено {counts[201]}"
    assert counts[409] == concurrency - 1, f"Ожидалось {concurrency - 1} ответов 409, получено {counts[409]}"
    print("OK: 0 случаев double-booking!")


async def scenario_retry(base_url: str, event_id: str, seat_id: str):
    print(f"\n=== [2] Потеря ответа и идемпотентный повтор ({event_id}/{seat_id}) ===")
    idem_key = f"demo-retry-{uuid.uuid4().hex[:8]}"
    payload = {"event_id": event_id, "seat_id": seat_id, "user_id": "user_retry"}

    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        print(f"Отправляем hold с X-Debug-Drop-Response: true (Idempotency-Key={idem_key})...")
        dropped = False
        try:
            await client.post(
                "/api/v1/bookings/hold",
                json=payload,
                headers={"Idempotency-Key": idem_key, "X-Debug-Drop-Response": "true"},
            )
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
            dropped = True
            print(f"Обрыв соединения на клиенте (ожидаемо): {type(exc).__name__}")

        if not dropped:
            print("ВНИМАНИЕ: соединение не было разорвано (проверьте, что стенд запущен с DEMO_FAULTS=1)")

        print("Повторяем hold с тем же Idempotency-Key...")
        r1 = await client.post("/api/v1/bookings/hold", json=payload, headers={"Idempotency-Key": idem_key})
        print(f"Повтор #1: status={r1.status_code}, Idempotent-Replay={r1.headers.get('Idempotent-Replay')}, body={r1.json()}")
        assert r1.status_code == 201
        assert r1.headers.get("Idempotent-Replay") == "true"

        r2 = await client.post("/api/v1/bookings/hold", json=payload, headers={"Idempotency-Key": idem_key})
        print(f"Повтор #2: status={r2.status_code}, Idempotent-Replay={r2.headers.get('Idempotent-Replay')}, booking_id={r2.json()['booking_id']}")
        assert r2.json()["booking_id"] == r1.json()["booking_id"]
        assert r2.json()["expires_at"] == r1.json()["expires_at"]
    print("OK: booking_id и expires_at совпали, дубликата нет!")


async def scenario_failover(base_url: str, event_id: str, seat_id: str):
    print(f"\n=== [3] Failover с сохранностью подтверждённого билета ({event_id}/{seat_id}) ===")
    hold_key = f"demo-fo-hold-{uuid.uuid4().hex[:8]}"
    confirm_key = f"demo-fo-conf-{uuid.uuid4().hex[:8]}"

    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        # Check current leader of Shard 0
        st_resp = await client.get("/api/v1/cluster/status")
        st_resp.raise_for_status()
        shard_info = st_resp.json()["shard_0"]
        leader_container = _container_name_from_url(shard_info["leader_url"])
        old_term = shard_info["term"]
        print(f"Текущий Leader Shard 0: {leader_container} (term={old_term}, mode={shard_info['mode']})")

        # 1. Hold
        r_hold = await client.post(
            "/api/v1/bookings/hold",
            json={"event_id": event_id, "seat_id": seat_id, "user_id": "user_vip"},
            headers={"Idempotency-Key": hold_key},
        )
        assert r_hold.status_code == 201, f"Hold failed: {r_hold.status_code} {r_hold.text}"
        booking_id = r_hold.json()["booking_id"]
        print(f"1. Hold выполнен: booking_id={booking_id}, replicated={r_hold.json()['replicated']}")

        # 2. Confirm with dropped response
        print(f"2. Отправляем confirm с X-Debug-Drop-Response: true (key={confirm_key})...")
        try:
            await client.post(
                "/api/v1/bookings/confirm",
                json={"event_id": event_id, "booking_id": booking_id, "user_id": "user_vip"},
                headers={"Idempotency-Key": confirm_key, "X-Debug-Drop-Response": "true"},
            )
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
            print(f"   Ответ клиенту потерян (ожидаемо): {type(exc).__name__}")

        # 3. Stop leader container
        print(f"3. Останавливаем контейнер Leader: docker stop {leader_container} ...")
        subprocess.run(["docker", "stop", leader_container], check=True)

        # 4. Wait for failover
        print("4. Ожидаем переключения лидера (Failover)...")
        new_leader = None
        for _ in range(20):
            await asyncio.sleep(0.5)
            s = (await client.get("/api/v1/cluster/status")).json()["shard_0"]
            if s["term"] > old_term and s["mode"] != "SWITCHING":
                new_leader = _container_name_from_url(s["leader_url"])
                print(f"   Failover завершён! Новый Leader: {new_leader} (term={s['term']}, mode={s['mode']})")
                break
        assert new_leader is not None, "Failover не произошёл за 10 секунд"

        # 5. Retry confirm with same Idempotency-Key
        print("5. Повторяем confirm тем же Idempotency-Key на новом Leader...")
        r_conf = await client.post(
            "/api/v1/bookings/confirm",
            json={"event_id": event_id, "booking_id": booking_id, "user_id": "user_vip"},
            headers={"Idempotency-Key": confirm_key},
        )
        print(f"   Ответ: {r_conf.status_code}, Idempotent-Replay={r_conf.headers.get('Idempotent-Replay')}, body={r_conf.json()}")
        assert r_conf.status_code == 200
        assert r_conf.json()["status"] == "BOOKED"
        assert r_conf.headers.get("Idempotent-Replay") == "true"

        # 6. Another user tries to hold the same seat
        print("6. Другой пользователь пытается занять это же место...")
        r_other = await client.post(
            "/api/v1/bookings/hold",
            json={"event_id": event_id, "seat_id": seat_id, "user_id": "user_intruder"},
            headers={"Idempotency-Key": f"demo-fo-intruder-{uuid.uuid4().hex[:8]}"},
        )
        print(f"   Ответ: {r_other.status_code}, body={r_other.json()}")
        assert r_other.status_code == 409
        assert r_other.json()["error"] == "SEAT_TAKEN"

        print(f"\nЗапускаем прежний Leader обратно: docker start {leader_container} ...")
        subprocess.run(["docker", "start", leader_container], check=True)
    print("OK: Подтверждённый билет сохранён после Failover!")


async def main():
    parser = argparse.ArgumentParser(description="TicketNode CLI Demo Client")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API Gateway base URL")
    parser.add_argument(
        "--scenario",
        choices=["concurrency", "retry", "failover", "all"],
        default="all",
        help="Demo scenario to run",
    )
    parser.add_argument("--event-id", default=None, help="Event ID (defaults to first event from /api/v1/events)")
    parser.add_argument("--seat-id", default=None, help="Seat ID")
    parser.add_argument("--concurrency", type=int, default=20, help="Number of parallel hold requests")
    args = parser.parse_args()

    async with httpx.AsyncClient() as client:
        events = await fetch_events(client, args.base_url)
    print(f"Каталог мероприятий из GET /api/v1/events: {events}")
    default_event = args.event_id or events[0]["event_id"]

    if args.scenario == "concurrency":
        await scenario_concurrency(args.base_url, default_event, args.seat_id or "A1", args.concurrency)
    elif args.scenario == "retry":
        await scenario_retry(args.base_url, default_event, args.seat_id or "A2")
    elif args.scenario == "failover":
        await scenario_failover(args.base_url, default_event, args.seat_id or "A3")
    elif args.scenario == "all":
        await scenario_concurrency(args.base_url, default_event, "A1", args.concurrency)
        await scenario_retry(args.base_url, default_event, "A2")
        await scenario_failover(args.base_url, default_event, "A3")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except AssertionError as e:
        print(f"DEMO ASSERTION FAILED: {e}", file=sys.stderr)
        sys.exit(1)
