import json
import os
import sqlite3
import uuid
from typing import Any

from common.config import IDEMPOTENCY_TTL_MS, now_ms, shard_for_event


class StorageError(Exception):
    def __init__(self, status_code: int, error_code: str, detail: str = "", extra: dict[str, Any] | None = None):
        super().__init__(detail or error_code)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail or error_code
        self.extra = extra or {}


class ShardStorage:
    def __init__(self, db_path: str, shard_id: int, seed_events: list[dict[str, Any]]):
        self.db_path = db_path
        self.shard_id = shard_id
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed(seed_events)

    def close(self):
        self.conn.close()

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=FULL;")
        cur.execute("PRAGMA busy_timeout=5000;")

        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                title TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS seats (
                event_id TEXT NOT NULL,
                seat_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'FREE',
                booking_id TEXT,
                hold_expires_at INTEGER,
                PRIMARY KEY (event_id, seat_id)
            );

            CREATE TABLE IF NOT EXISTS bookings (
                booking_id TEXT PRIMARY KEY,
                event_id TEXT NOT NULL,
                seat_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                status TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                confirmed_at INTEGER
            );

            CREATE UNIQUE INDEX IF NOT EXISTS uq_active_booking_seat
                ON bookings(event_id, seat_id)
                WHERE status IN ('HELD', 'BOOKED');

            CREATE TABLE IF NOT EXISTS idempotency_keys (
                event_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                idem_key TEXT NOT NULL,
                op TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                booking_id TEXT,
                lsn INTEGER NOT NULL,
                term INTEGER NOT NULL,
                replicated INTEGER NOT NULL DEFAULT 0,
                status_code INTEGER NOT NULL,
                response_body TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                PRIMARY KEY (event_id, user_id, idem_key)
            );

            CREATE TABLE IF NOT EXISTS wal_log (
                lsn INTEGER PRIMARY KEY,
                term INTEGER NOT NULL,
                op TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS replica_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                role TEXT NOT NULL DEFAULT 'FOLLOWER',
                current_term INTEGER NOT NULL DEFAULT 0,
                applied_lsn INTEGER NOT NULL DEFAULT 0
            );
            """
        )

        # Nodes are passive on startup: always start as FOLLOWER, preserving term and applied_lsn
        cur.execute("BEGIN IMMEDIATE")
        try:
            row = cur.execute("SELECT id FROM replica_state WHERE id = 1").fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO replica_state (id, role, current_term, applied_lsn) VALUES (1, 'FOLLOWER', 0, 0)"
                )
            else:
                cur.execute("UPDATE replica_state SET role = 'FOLLOWER' WHERE id = 1")
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def _seed(self, seed_events: list[dict[str, Any]]):
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            for ev in seed_events:
                eid = ev["event_id"]
                if shard_for_event(eid) != self.shard_id:
                    continue
                cur.execute(
                    "INSERT OR IGNORE INTO events (event_id, title) VALUES (?, ?)",
                    (eid, ev["title"]),
                )
                for seat_id in ev["seats"]:
                    cur.execute(
                        "INSERT OR IGNORE INTO seats (event_id, seat_id, status, booking_id, hold_expires_at) "
                        "VALUES (?, ?, 'FREE', NULL, NULL)",
                        (eid, seat_id),
                    )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def get_replica_state(self) -> dict[str, Any]:
        cur = self.conn.cursor()
        row = cur.execute("SELECT role, current_term, applied_lsn FROM replica_state WHERE id = 1").fetchone()
        last_wal = cur.execute("SELECT term FROM wal_log ORDER BY lsn DESC LIMIT 1").fetchone()
        return {
            "role": row["role"],
            "current_term": row["current_term"],
            "applied_lsn": row["applied_lsn"],
            "last_log_term": last_wal["term"] if last_wal else 0,
        }

    def set_role(self, role: str, term: int):
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            row = cur.execute("SELECT current_term FROM replica_state WHERE id = 1").fetchone()
            if term < row["current_term"]:
                cur.execute("ROLLBACK")
                raise StorageError(409, "STALE_TERM", f"Requested term {term} < current_term {row['current_term']}")
            cur.execute(
                "UPDATE replica_state SET role = ?, current_term = ? WHERE id = 1",
                (role, term),
            )
            cur.execute("COMMIT")
        except StorageError:
            raise
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def get_seats(self, event_id: str, now: int | None = None) -> tuple[list[dict[str, str]], int] | None:
        now = now if now is not None else now_ms()
        cur = self.conn.cursor()
        ev = cur.execute("SELECT event_id FROM events WHERE event_id = ?", (event_id,)).fetchone()
        if ev is None:
            return None
        state = cur.execute("SELECT applied_lsn FROM replica_state WHERE id = 1").fetchone()
        rows = cur.execute(
            "SELECT seat_id, status, hold_expires_at FROM seats WHERE event_id = ? ORDER BY length(seat_id), seat_id",
            (event_id,),
        ).fetchall()
        seats = []
        for r in rows:
            st = r["status"]
            if st == "HELD" and r["hold_expires_at"] is not None and r["hold_expires_at"] <= now:
                st = "FREE"
            seats.append({"seat_id": r["seat_id"], "status": st})
        return seats, state["applied_lsn"]

    def get_idempotency_record(
        self, event_id: str, user_id: str, idem_key: str, now: int | None = None
    ) -> dict[str, Any] | None:
        now = now if now is not None else now_ms()
        cur = self.conn.cursor()
        row = cur.execute(
            """
            SELECT event_id, user_id, idem_key, op, request_hash, booking_id, lsn, term,
                   replicated, status_code, response_body, expires_at
            FROM idempotency_keys
            WHERE event_id = ? AND user_id = ? AND idem_key = ? AND expires_at > ?
            """,
            (event_id, user_id, idem_key, now),
        ).fetchone()
        return dict(row) if row else None

    def get_booking(self, booking_id: str) -> dict[str, Any] | None:
        cur = self.conn.cursor()
        row = cur.execute("SELECT * FROM bookings WHERE booking_id = ?", (booking_id,)).fetchone()
        return dict(row) if row else None

    def get_wal_entry(self, lsn: int) -> dict[str, Any] | None:
        cur = self.conn.cursor()
        row = cur.execute(
            "SELECT lsn, term, op, payload, created_at FROM wal_log WHERE lsn = ?", (lsn,)
        ).fetchone()
        if not row:
            return None
        return {
            "lsn": row["lsn"],
            "term": row["term"],
            "op": row["op"],
            "payload": json.loads(row["payload"]),
            "created_at": row["created_at"],
        }

    def mark_idempotency_replicated(
        self, event_id: str, user_id: str, idem_key: str, response_override: dict[str, Any] | None = None
    ):
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            if response_override is not None:
                cur.execute(
                    "UPDATE idempotency_keys SET replicated = 1, response_body = ? "
                    "WHERE event_id = ? AND user_id = ? AND idem_key = ?",
                    (json.dumps(response_override, ensure_ascii=False), event_id, user_id, idem_key),
                )
            else:
                cur.execute(
                    "UPDATE idempotency_keys SET replicated = 1 "
                    "WHERE event_id = ? AND user_id = ? AND idem_key = ?",
                    (event_id, user_id, idem_key),
                )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def mark_replicated_up_to(self, lsn: int):
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.execute(
                "UPDATE idempotency_keys SET replicated = 1 WHERE lsn <= ? AND replicated = 0",
                (lsn,),
            )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def cleanup_expired_idempotency_keys(self, now: int | None = None) -> int:
        now = now if now is not None else now_ms()
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.execute("DELETE FROM idempotency_keys WHERE expires_at <= ?", (now,))
            deleted = cur.rowcount
            cur.execute("COMMIT")
            return deleted
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def execute_hold(
        self,
        event_id: str,
        seat_id: str,
        user_id: str,
        idem_key: str,
        request_hash: str,
        ttl_ms: int,
        now: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically hold a seat locally on Leader and append a WAL entry.
        Returns (wal_entry, response_body).
        """
        now = now if now is not None else now_ms()
        expires_at = now + ttl_ms
        idem_expires_at = now + IDEMPOTENCY_TTL_MS
        booking_id = f"b_{uuid.uuid4().hex[:12]}"

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            ev = cur.execute("SELECT event_id FROM events WHERE event_id = ?", (event_id,)).fetchone()
            if ev is None:
                cur.execute("ROLLBACK")
                raise StorageError(404, "EVENT_NOT_FOUND", f"Event {event_id} not found")

            seat = cur.execute(
                "SELECT status, booking_id, hold_expires_at FROM seats WHERE event_id = ? AND seat_id = ?",
                (event_id, seat_id),
            ).fetchone()
            if seat is None:
                cur.execute("ROLLBACK")
                raise StorageError(404, "SEAT_NOT_FOUND", f"Seat {seat_id} not found in {event_id}")

            expired_booking_id = None
            if seat["status"] == "HELD" and seat["hold_expires_at"] is not None and seat["hold_expires_at"] <= now:
                expired_booking_id = seat["booking_id"]

            cur.execute(
                """
                UPDATE seats
                SET status = 'HELD', booking_id = ?, hold_expires_at = ?
                WHERE event_id = ? AND seat_id = ?
                  AND (status = 'FREE' OR (status = 'HELD' AND hold_expires_at <= ?))
                """,
                (booking_id, expires_at, event_id, seat_id, now),
            )
            if cur.rowcount == 0:
                cur.execute("ROLLBACK")
                raise StorageError(409, "SEAT_TAKEN", f"Seat {seat_id} is already taken")

            # Expire previous stale hold BEFORE inserting new active booking (unique partial index)
            if expired_booking_id:
                cur.execute(
                    "UPDATE bookings SET status = 'EXPIRED' WHERE booking_id = ? AND status = 'HELD'",
                    (expired_booking_id,),
                )
            cur.execute(
                "UPDATE bookings SET status = 'EXPIRED' WHERE event_id = ? AND seat_id = ? AND status = 'HELD' AND expires_at <= ?",
                (event_id, seat_id, now),
            )

            cur.execute(
                """
                INSERT INTO bookings (booking_id, event_id, seat_id, user_id, status, expires_at, created_at, confirmed_at)
                VALUES (?, ?, ?, ?, 'HELD', ?, ?, NULL)
                """,
                (booking_id, event_id, seat_id, user_id, expires_at, now),
            )

            st = cur.execute("SELECT current_term, applied_lsn FROM replica_state WHERE id = 1").fetchone()
            term = st["current_term"]
            lsn = st["applied_lsn"] + 1

            response_body = {
                "booking_id": booking_id,
                "event_id": event_id,
                "seat_id": seat_id,
                "user_id": user_id,
                "status": "HELD",
                "expires_at": expires_at,
                "replicated": False,
            }

            wal_payload = {
                "event_id": event_id,
                "seat_id": seat_id,
                "booking_id": booking_id,
                "user_id": user_id,
                "expires_at": expires_at,
                "created_at": now,
                "expired_booking_id": expired_booking_id,
                "idempotency": {
                    "event_id": event_id,
                    "user_id": user_id,
                    "key": idem_key,
                    "op": "hold",
                    "request_hash": request_hash,
                    "booking_id": booking_id,
                    "status_code": 201,
                    "response": {**response_body, "replicated": True},
                    "expires_at": idem_expires_at,
                },
            }

            cur.execute(
                """
                INSERT INTO idempotency_keys (
                    event_id, user_id, idem_key, op, request_hash, booking_id,
                    lsn, term, replicated, status_code, response_body, expires_at
                ) VALUES (?, ?, ?, 'hold', ?, ?, ?, ?, 0, 201, ?, ?)
                """,
                (
                    event_id,
                    user_id,
                    idem_key,
                    request_hash,
                    booking_id,
                    lsn,
                    term,
                    json.dumps(response_body, ensure_ascii=False),
                    idem_expires_at,
                ),
            )

            cur.execute(
                "INSERT INTO wal_log (lsn, term, op, payload, created_at) VALUES (?, ?, 'hold', ?, ?)",
                (lsn, term, json.dumps(wal_payload, ensure_ascii=False), now),
            )
            cur.execute("UPDATE replica_state SET applied_lsn = ? WHERE id = 1", (lsn,))
            cur.execute("COMMIT")

            wal_entry = {
                "lsn": lsn,
                "term": term,
                "op": "hold",
                "payload": wal_payload,
                "created_at": now,
            }
            return wal_entry, response_body
        except StorageError:
            raise
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def execute_confirm(
        self,
        event_id: str,
        booking_id: str,
        user_id: str,
        idem_key: str,
        request_hash: str,
        now: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically confirm a held booking locally on Leader and append a WAL entry.
        Returns (wal_entry, response_body).
        """
        now = now if now is not None else now_ms()
        idem_expires_at = now + IDEMPOTENCY_TTL_MS

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            booking = cur.execute(
                "SELECT * FROM bookings WHERE booking_id = ? AND event_id = ?",
                (booking_id, event_id),
            ).fetchone()
            if booking is None:
                cur.execute("ROLLBACK")
                raise StorageError(404, "BOOKING_NOT_FOUND", f"Booking {booking_id} not found")

            if booking["user_id"] != user_id:
                cur.execute("ROLLBACK")
                raise StorageError(403, "NOT_OWNER", "Booking belongs to another user")

            if booking["status"] != "HELD" or booking["expires_at"] <= now:
                cur.execute("ROLLBACK")
                raise StorageError(409, "HOLD_EXPIRED", "Hold has expired", extra={"booking_id": booking_id})

            seat_id = booking["seat_id"]

            cur.execute(
                "UPDATE bookings SET status = 'BOOKED', confirmed_at = ? WHERE booking_id = ? AND status = 'HELD'",
                (now, booking_id),
            )
            if cur.rowcount == 0:
                cur.execute("ROLLBACK")
                raise StorageError(409, "HOLD_EXPIRED", "Hold is no longer active", extra={"booking_id": booking_id})

            cur.execute(
                "UPDATE seats SET status = 'BOOKED', hold_expires_at = NULL "
                "WHERE event_id = ? AND seat_id = ? AND booking_id = ? AND status = 'HELD'",
                (event_id, seat_id, booking_id),
            )
            if cur.rowcount == 0:
                cur.execute("ROLLBACK")
                raise StorageError(409, "HOLD_EXPIRED", "Seat is no longer held by this booking", extra={"booking_id": booking_id})

            st = cur.execute("SELECT current_term, applied_lsn FROM replica_state WHERE id = 1").fetchone()
            term = st["current_term"]
            lsn = st["applied_lsn"] + 1

            response_body = {
                "booking_id": booking_id,
                "event_id": event_id,
                "seat_id": seat_id,
                "user_id": user_id,
                "status": "BOOKED",
                "confirmed_at": now,
            }

            wal_payload = {
                "event_id": event_id,
                "seat_id": seat_id,
                "booking_id": booking_id,
                "user_id": user_id,
                "confirmed_at": now,
                "idempotency": {
                    "event_id": event_id,
                    "user_id": user_id,
                    "key": idem_key,
                    "op": "confirm",
                    "request_hash": request_hash,
                    "booking_id": booking_id,
                    "status_code": 200,
                    "response": response_body,
                    "expires_at": idem_expires_at,
                },
            }

            cur.execute(
                """
                INSERT INTO idempotency_keys (
                    event_id, user_id, idem_key, op, request_hash, booking_id,
                    lsn, term, replicated, status_code, response_body, expires_at
                ) VALUES (?, ?, ?, 'confirm', ?, ?, ?, ?, 0, 200, ?, ?)
                """,
                (
                    event_id,
                    user_id,
                    idem_key,
                    request_hash,
                    booking_id,
                    lsn,
                    term,
                    json.dumps(response_body, ensure_ascii=False),
                    idem_expires_at,
                ),
            )

            cur.execute(
                "INSERT INTO wal_log (lsn, term, op, payload, created_at) VALUES (?, ?, 'confirm', ?, ?)",
                (lsn, term, json.dumps(wal_payload, ensure_ascii=False), now),
            )
            cur.execute("UPDATE replica_state SET applied_lsn = ? WHERE id = 1", (lsn,))
            cur.execute("COMMIT")

            wal_entry = {
                "lsn": lsn,
                "term": term,
                "op": "confirm",
                "payload": wal_payload,
                "created_at": now,
            }
            return wal_entry, response_body
        except StorageError:
            raise
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def execute_expire_holds(self, now: int | None = None, booking_id: str | None = None) -> list[dict[str, Any]]:
        """Expire all HELD bookings whose expires_at <= now (optionally filtered by booking_id).
        Returns list of generated WAL entries.
        """
        now = now if now is not None else now_ms()
        cur = self.conn.cursor()
        if booking_id:
            rows = cur.execute(
                "SELECT booking_id, event_id, seat_id FROM bookings WHERE booking_id = ? AND status = 'HELD' AND expires_at <= ?",
                (booking_id, now),
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT booking_id, event_id, seat_id FROM bookings WHERE status = 'HELD' AND expires_at <= ?",
                (now,),
            ).fetchall()

        entries: list[dict[str, Any]] = []
        for r in rows:
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    "UPDATE bookings SET status = 'EXPIRED' WHERE booking_id = ? AND status = 'HELD'",
                    (r["booking_id"],),
                )
                if cur.rowcount == 0:
                    cur.execute("ROLLBACK")
                    continue
                # Crucial check: only release seat if it is still held by THIS booking_id
                cur.execute(
                    "UPDATE seats SET status = 'FREE', booking_id = NULL, hold_expires_at = NULL "
                    "WHERE event_id = ? AND seat_id = ? AND booking_id = ? AND status = 'HELD'",
                    (r["event_id"], r["seat_id"], r["booking_id"]),
                )
                st = cur.execute("SELECT current_term, applied_lsn FROM replica_state WHERE id = 1").fetchone()
                term = st["current_term"]
                lsn = st["applied_lsn"] + 1
                payload = {
                    "event_id": r["event_id"],
                    "seat_id": r["seat_id"],
                    "booking_id": r["booking_id"],
                }
                cur.execute(
                    "INSERT INTO wal_log (lsn, term, op, payload, created_at) VALUES (?, ?, 'release', ?, ?)",
                    (lsn, term, json.dumps(payload, ensure_ascii=False), now),
                )
                cur.execute("UPDATE replica_state SET applied_lsn = ? WHERE id = 1", (lsn,))
                cur.execute("COMMIT")
                entries.append(
                    {
                        "lsn": lsn,
                        "term": term,
                        "op": "release",
                        "payload": payload,
                        "created_at": now,
                    }
                )
            except Exception:
                cur.execute("ROLLBACK")
                raise
        return entries

    def apply_wal_entry(self, entry: dict[str, Any]) -> tuple[str, int]:
        """Apply a single WAL entry on Follower.
        Returns (status, applied_lsn) where status is one of: 'APPLIED', 'DUPLICATE'.
        Raises StorageError(409, 'STALE_TERM') or StorageError(409, 'GAP').
        """
        lsn = int(entry["lsn"])
        term = int(entry["term"])
        op = entry["op"]
        payload = entry["payload"]
        created_at = int(entry.get("created_at", now_ms()))

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            st = cur.execute("SELECT current_term, applied_lsn FROM replica_state WHERE id = 1").fetchone()
            cur_term = st["current_term"]
            applied_lsn = st["applied_lsn"]

            if term < cur_term:
                cur.execute("ROLLBACK")
                raise StorageError(409, "STALE_TERM", f"WAL term {term} < current_term {cur_term}")

            if lsn <= applied_lsn:
                cur.execute("ROLLBACK")
                return "DUPLICATE", applied_lsn

            if lsn > applied_lsn + 1:
                cur.execute("ROLLBACK")
                raise StorageError(
                    409,
                    "GAP",
                    f"Expected lsn {applied_lsn + 1}, got {lsn}",
                    extra={"applied_lsn": applied_lsn},
                )

            if op == "hold":
                expired_bid = payload.get("expired_booking_id")
                if expired_bid:
                    cur.execute(
                        "UPDATE bookings SET status = 'EXPIRED' WHERE booking_id = ? AND status = 'HELD'",
                        (expired_bid,),
                    )
                # Ensure no stale HELD booking blocks the partial unique index
                cur.execute(
                    "UPDATE bookings SET status = 'EXPIRED' WHERE event_id = ? AND seat_id = ? AND status = 'HELD'",
                    (payload["event_id"], payload["seat_id"]),
                )
                cur.execute(
                    "UPDATE seats SET status = 'HELD', booking_id = ?, hold_expires_at = ? "
                    "WHERE event_id = ? AND seat_id = ?",
                    (payload["booking_id"], payload["expires_at"], payload["event_id"], payload["seat_id"]),
                )
                cur.execute(
                    """
                    INSERT OR REPLACE INTO bookings (
                        booking_id, event_id, seat_id, user_id, status, expires_at, created_at, confirmed_at
                    ) VALUES (?, ?, ?, ?, 'HELD', ?, ?, NULL)
                    """,
                    (
                        payload["booking_id"],
                        payload["event_id"],
                        payload["seat_id"],
                        payload["user_id"],
                        payload["expires_at"],
                        payload["created_at"],
                    ),
                )
            elif op == "confirm":
                cur.execute(
                    "UPDATE bookings SET status = 'BOOKED', confirmed_at = ? WHERE booking_id = ?",
                    (payload["confirmed_at"], payload["booking_id"]),
                )
                cur.execute(
                    "UPDATE seats SET status = 'BOOKED', hold_expires_at = NULL "
                    "WHERE event_id = ? AND seat_id = ? AND booking_id = ?",
                    (payload["event_id"], payload["seat_id"], payload["booking_id"]),
                )
            elif op == "release":
                cur.execute(
                    "UPDATE bookings SET status = 'EXPIRED' WHERE booking_id = ? AND status = 'HELD'",
                    (payload["booking_id"],),
                )
                cur.execute(
                    "UPDATE seats SET status = 'FREE', booking_id = NULL, hold_expires_at = NULL "
                    "WHERE event_id = ? AND seat_id = ? AND booking_id = ? AND status = 'HELD'",
                    (payload["event_id"], payload["seat_id"], payload["booking_id"]),
                )
            else:
                cur.execute("ROLLBACK")
                raise StorageError(400, "UNKNOWN_WAL_OP", f"Unknown WAL op: {op}")

            idem = payload.get("idempotency")
            if idem:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO idempotency_keys (
                        event_id, user_id, idem_key, op, request_hash, booking_id,
                        lsn, term, replicated, status_code, response_body, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        idem["event_id"],
                        idem["user_id"],
                        idem["key"],
                        idem["op"],
                        idem["request_hash"],
                        idem.get("booking_id"),
                        lsn,
                        term,
                        idem["status_code"],
                        json.dumps(idem["response"], ensure_ascii=False),
                        idem["expires_at"],
                    ),
                )

            cur.execute(
                "INSERT INTO wal_log (lsn, term, op, payload, created_at) VALUES (?, ?, ?, ?, ?)",
                (lsn, term, op, json.dumps(payload, ensure_ascii=False), created_at),
            )
            new_term = max(cur_term, term)
            cur.execute(
                "UPDATE replica_state SET current_term = ?, applied_lsn = ? WHERE id = 1",
                (new_term, lsn),
            )
            cur.execute("COMMIT")
            return "APPLIED", lsn
        except StorageError:
            raise
        except Exception:
            cur.execute("ROLLBACK")
            raise

    def get_wal_since(self, from_lsn: int, last_log_term: int, limit: int = 100) -> list[dict[str, Any]]:
        """Return WAL entries starting at from_lsn.
        Raises StorageError(409, 'DIVERGED') if follower's log prefix diverges from leader.
        """
        cur = self.conn.cursor()
        if from_lsn > 1:
            prev_lsn = from_lsn - 1
            prev_row = cur.execute("SELECT term FROM wal_log WHERE lsn = ?", (prev_lsn,)).fetchone()
            if prev_row is None or prev_row["term"] != last_log_term:
                raise StorageError(409, "DIVERGED", "Follower WAL diverged from leader")

        rows = cur.execute(
            "SELECT lsn, term, op, payload, created_at FROM wal_log WHERE lsn >= ? ORDER BY lsn ASC LIMIT ?",
            (from_lsn, limit),
        ).fetchall()
        return [
            {
                "lsn": r["lsn"],
                "term": r["term"],
                "op": r["op"],
                "payload": json.loads(r["payload"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def create_snapshot(self) -> dict[str, Any]:
        cur = self.conn.cursor()
        st = cur.execute("SELECT current_term, applied_lsn FROM replica_state WHERE id = 1").fetchone()
        return {
            "current_term": st["current_term"],
            "applied_lsn": st["applied_lsn"],
            "events": [dict(r) for r in cur.execute("SELECT * FROM events").fetchall()],
            "seats": [dict(r) for r in cur.execute("SELECT * FROM seats").fetchall()],
            "bookings": [dict(r) for r in cur.execute("SELECT * FROM bookings").fetchall()],
            "idempotency_keys": [dict(r) for r in cur.execute("SELECT * FROM idempotency_keys").fetchall()],
            "wal_log": [dict(r) for r in cur.execute("SELECT * FROM wal_log ORDER BY lsn ASC").fetchall()],
        }

    def load_snapshot(self, snapshot: dict[str, Any]):
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.execute("DELETE FROM bookings")
            cur.execute("DELETE FROM seats")
            cur.execute("DELETE FROM events")
            cur.execute("DELETE FROM idempotency_keys")
            cur.execute("DELETE FROM wal_log")

            for r in snapshot["events"]:
                cur.execute(
                    "INSERT INTO events (event_id, title) VALUES (?, ?)",
                    (r["event_id"], r["title"]),
                )
            for r in snapshot["seats"]:
                cur.execute(
                    "INSERT INTO seats (event_id, seat_id, status, booking_id, hold_expires_at) VALUES (?, ?, ?, ?, ?)",
                    (r["event_id"], r["seat_id"], r["status"], r["booking_id"], r["hold_expires_at"]),
                )
            for r in snapshot["bookings"]:
                cur.execute(
                    "INSERT INTO bookings (booking_id, event_id, seat_id, user_id, status, expires_at, created_at, confirmed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        r["booking_id"],
                        r["event_id"],
                        r["seat_id"],
                        r["user_id"],
                        r["status"],
                        r["expires_at"],
                        r["created_at"],
                        r["confirmed_at"],
                    ),
                )
            for r in snapshot["idempotency_keys"]:
                cur.execute(
                    "INSERT INTO idempotency_keys (event_id, user_id, idem_key, op, request_hash, booking_id, "
                    "lsn, term, replicated, status_code, response_body, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)",
                    (
                        r["event_id"],
                        r["user_id"],
                        r["idem_key"],
                        r["op"],
                        r["request_hash"],
                        r["booking_id"],
                        r["lsn"],
                        r["term"],
                        r["status_code"],
                        r["response_body"],
                        r["expires_at"],
                    ),
                )
            for r in snapshot["wal_log"]:
                cur.execute(
                    "INSERT INTO wal_log (lsn, term, op, payload, created_at) VALUES (?, ?, ?, ?, ?)",
                    (r["lsn"], r["term"], r["op"], r["payload"], r["created_at"]),
                )

            cur.execute(
                "UPDATE replica_state SET role = 'FOLLOWER', current_term = ?, applied_lsn = ? WHERE id = 1",
                (snapshot["current_term"], snapshot["applied_lsn"]),
            )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
