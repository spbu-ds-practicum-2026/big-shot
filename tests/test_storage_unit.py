import os
import tempfile
import unittest

from common.config import compute_request_hash, load_seed_events, shard_for_event
from shard_node.storage import ShardStorage, StorageError


class TestShardStorage(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.seed = load_seed_events("seed/events.json")
        self.leader_db = os.path.join(self.tmpdir.name, "leader.db")
        self.follower_db = os.path.join(self.tmpdir.name, "follower.db")
        self.leader = ShardStorage(self.leader_db, shard_id=0, seed_events=self.seed)
        self.follower = ShardStorage(self.follower_db, shard_id=0, seed_events=self.seed)
        self.leader.set_role("LEADER", 1)
        self.follower.set_role("FOLLOWER", 1)

    def tearDown(self):
        self.leader.close()
        self.follower.close()
        self.tmpdir.cleanup()

    def test_sharding_deterministic(self):
        self.assertEqual(shard_for_event("event_1"), 0)
        self.assertEqual(shard_for_event("event_4"), 1)
        # Shard 0 has only event_1, not event_4
        self.assertIsNotNone(self.leader.get_seats("event_1"))
        self.assertIsNone(self.leader.get_seats("event_4"))

    def test_hold_confirm_and_wal_replication(self):
        t0 = 1_700_000_000_000
        h_hold = compute_request_hash("hold", "event_1", "A1", "user_A")
        wal1, resp1 = self.leader.execute_hold("event_1", "A1", "user_A", "k1", h_hold, ttl_ms=12_000, now=t0)
        self.assertEqual(wal1["lsn"], 1)
        self.assertEqual(resp1["status"], "HELD")

        # Duplicate hold by another user must fail with SEAT_TAKEN
        with self.assertRaises(StorageError) as ctx:
            self.leader.execute_hold("event_1", "A1", "user_B", "k2", "hash2", ttl_ms=12_000, now=t0 + 100)
        self.assertEqual(ctx.exception.error_code, "SEAT_TAKEN")

        # Apply WAL on follower + idempotent duplicate delivery
        st, lsn = self.follower.apply_wal_entry(wal1)
        self.assertEqual((st, lsn), ("APPLIED", 1))
        st_dup, lsn_dup = self.follower.apply_wal_entry(wal1)
        self.assertEqual((st_dup, lsn_dup), ("DUPLICATE", 1))

        # Confirm on leader
        h_conf = compute_request_hash("confirm", "event_1", resp1["booking_id"], "user_A")
        wal2, resp2 = self.leader.execute_confirm("event_1", resp1["booking_id"], "user_A", "c1", h_conf, now=t0 + 1000)
        self.assertEqual(wal2["lsn"], 2)
        self.assertEqual(resp2["status"], "BOOKED")

        # Apply confirm on follower -> idempotency record must have replicated=1
        st2, lsn2 = self.follower.apply_wal_entry(wal2)
        self.assertEqual((st2, lsn2), ("APPLIED", 2))
        rec = self.follower.get_idempotency_record("event_1", "user_A", "c1", now=t0 + 2000)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["replicated"], 1)

    def test_expired_hold_takeover_without_background_expiry(self):
        # Covers T4 step 3: takeover of expired HELD seat before background release runs
        t0 = 1_700_000_000_000
        wal1, r1 = self.leader.execute_hold("event_1", "A3", "user_A", "kA", "hA", ttl_ms=12_000, now=t0)
        self.follower.apply_wal_entry(wal1)

        # At t0 + 13s, background expiry hasn't run, so booking A is still HELD in DB
        self.assertEqual(self.leader.get_booking(r1["booking_id"])["status"], "HELD")
        # Read shows A3 as FREE even before background release
        seats, _ = self.leader.get_seats("event_1", now=t0 + 13_000)
        a3 = next(s for s in seats if s["seat_id"] == "A3")
        self.assertEqual(a3["status"], "FREE")

        # user_B takes A3 -> must expire user_A booking first (no unique index violation)
        wal2, r2 = self.leader.execute_hold("event_1", "A3", "user_B", "kB", "hB", ttl_ms=12_000, now=t0 + 13_000)
        self.assertEqual(wal2["payload"]["expired_booking_id"], r1["booking_id"])
        self.assertEqual(self.leader.get_booking(r1["booking_id"])["status"], "EXPIRED")
        self.assertEqual(self.leader.get_booking(r2["booking_id"])["status"], "HELD")

        # Replicate to follower -> must also succeed cleanly
        self.follower.apply_wal_entry(wal2)
        self.assertEqual(self.follower.get_booking(r1["booking_id"])["status"], "EXPIRED")
        self.assertEqual(self.follower.get_booking(r2["booking_id"])["status"], "HELD")

    def test_wal_divergence_and_snapshot_recovery(self):
        # Covers T9a: leader writes unreplicated hold in term 1, fails over, new leader writes in term 2
        t0 = 1_700_000_000_000
        # Unreplicated hold on old leader (term 1, lsn 1)
        self.leader.execute_hold("event_1", "A1", "user_A", "kA", "hA", ttl_ms=30_000, now=t0)

        # Follower promoted to term 2 and writes hold for user_B (term 2, lsn 1)
        self.follower.set_role("LEADER", 2)
        self.follower.execute_hold("event_1", "A1", "user_B", "kB", "hB", ttl_ms=30_000, now=t0 + 5000)

        # Old leader comes back as follower with applied_lsn=1, last_log_term=1
        self.leader.set_role("FOLLOWER", 2)
        old_st = self.leader.get_replica_state()
        self.assertEqual((old_st["applied_lsn"], old_st["last_log_term"]), (1, 1))

        # Catchup against new leader detects DIVERGED
        with self.assertRaises(StorageError) as ctx:
            self.follower.get_wal_since(from_lsn=old_st["applied_lsn"] + 1, last_log_term=old_st["last_log_term"])
        self.assertEqual(ctx.exception.error_code, "DIVERGED")

        # Load snapshot from new leader -> states match
        snap = self.follower.create_snapshot()
        self.leader.load_snapshot(snap)
        self.assertEqual(self.leader.get_seats("event_1", now=t0 + 6000), self.follower.get_seats("event_1", now=t0 + 6000))
        self.assertEqual(self.leader.get_replica_state()["applied_lsn"], 1)
        self.assertEqual(self.leader.get_replica_state()["last_log_term"], 2)

    def test_passive_restart_preserves_term_and_lsn(self):
        t0 = 1_700_000_000_000
        self.leader.execute_hold("event_1", "A1", "user_A", "k1", "h1", ttl_ms=12_000, now=t0)
        self.leader.close()

        # Re-open DB (simulates container restart)
        restarted = ShardStorage(self.leader_db, shard_id=0, seed_events=self.seed)
        try:
            st = restarted.get_replica_state()
            self.assertEqual(st["role"], "FOLLOWER")
            self.assertEqual(st["current_term"], 1)
            self.assertEqual(st["applied_lsn"], 1)
        finally:
            restarted.close()


if __name__ == "__main__":
    unittest.main()
