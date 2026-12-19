import hashlib
import json
import os
import time
import zlib
from pathlib import Path
from typing import Any

NUM_SHARDS = 2
IDEMPOTENCY_TTL_MS = 24 * 60 * 60 * 1000  # 24 hours


def now_ms() -> int:
    return int(time.time() * 1000)


def shard_for_event(event_id: str, num_shards: int = NUM_SHARDS) -> int:
    return zlib.crc32(event_id.encode("utf-8")) % num_shards


def compute_request_hash(op: str, event_id: str, target_id: str, user_id: str) -> str:
    raw = f"{op}|{event_id}|{target_id}|{user_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def is_demo_faults_enabled() -> bool:
    return os.getenv("DEMO_FAULTS", "0").strip().lower() in ("1", "true", "yes")


def load_seed_events(seed_path: str | None = None) -> list[dict[str, Any]]:
    path = Path(seed_path or os.getenv("SEED_PATH", "seed/events.json"))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
