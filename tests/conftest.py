import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import httpx
import pytest

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
NODE_HOST_URLS = {
    "shard0-n1": "http://localhost:8101",
    "shard0-n2": "http://localhost:8102",
    "shard1-n1": "http://localhost:8111",
    "shard1-n2": "http://localhost:8112",
}
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))


def container_name(internal_url: str) -> str:
    return internal_url.replace("http://", "").replace("https://", "").split(":")[0]


def host_url(internal_url: str) -> str:
    return NODE_HOST_URLS[container_name(internal_url)]


def docker_cmd(*args: str):
    subprocess.run(["docker", *args], check=True)


def compose_up(hold_ttl: int = 12, demo_faults: int = 1, clean_data: bool = True):
    subprocess.run(["docker", "compose", "down", "-v"], check=False)
    if clean_data and DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    env = os.environ.copy()
    env["HOLD_TTL_SECONDS"] = str(hold_ttl)
    env["DEMO_FAULTS"] = str(demo_faults)
    subprocess.run(["docker", "compose", "up", "--build", "-d"], env=env, check=True)
    wait_cluster_in_sync()


def wait_cluster_in_sync(timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status", timeout=2.0)
            if r.status_code == 200:
                st = r.json()
                if st["shard_0"]["mode"] == "IN_SYNC" and st["shard_1"]["mode"] == "IN_SYNC":
                    return st
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Cluster did not reach IN_SYNC within timeout")


def wait_shard_mode(shard_key: str, target_mode: str, timeout: float = 15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status", timeout=2.0)
            if r.status_code == 200:
                s = r.json()[shard_key]
                if s["mode"] == target_mode:
                    return s
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"{shard_key} did not reach mode={target_mode}")


def wait_failover(shard_key: str, old_term: int, timeout: float = 12.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{GATEWAY_URL}/api/v1/cluster/status", timeout=2.0)
            if r.status_code == 200:
                s = r.json()[shard_key]
                if s["term"] > old_term and s["mode"] != "SWITCHING":
                    return s
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"{shard_key} did not fail over past term={old_term}")


_INSPECT_SQLITE_SCRIPT = (
    "import json, sqlite3; "
    "c = sqlite3.connect('/data/node.db'); "
    "c.row_factory = sqlite3.Row; "
    "print(json.dumps({"
    "'events': [dict(r) for r in c.execute('SELECT * FROM events ORDER BY event_id').fetchall()], "
    "'seats': [dict(r) for r in c.execute('SELECT * FROM seats ORDER BY event_id, seat_id').fetchall()], "
    "'bookings': [dict(r) for r in c.execute('SELECT * FROM bookings ORDER BY booking_id').fetchall()], "
    "'replica_state': dict(c.execute('SELECT * FROM replica_state WHERE id = 1').fetchone()), "
    "})); "
    "c.close()"
)


def read_sqlite_tables(node_name: str) -> dict:
    # Query /data/node.db inside the running container so SQLite WAL/SHM is read consistently
    # even on Windows/macOS Docker Desktop bind mounts.
    proc = subprocess.run(
        ["docker", "exec", node_name, "python", "-c", _INSPECT_SQLITE_SCRIPT],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout)

    # Fallback to direct host file read if container is currently stopped
    db_file = DATA_DIR / node_name / "node.db"
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    try:
        return {
            "events": [dict(r) for r in conn.execute("SELECT * FROM events ORDER BY event_id").fetchall()],
            "seats": [dict(r) for r in conn.execute("SELECT * FROM seats ORDER BY event_id, seat_id").fetchall()],
            "bookings": [dict(r) for r in conn.execute("SELECT * FROM bookings ORDER BY booking_id").fetchall()],
            "replica_state": dict(conn.execute("SELECT * FROM replica_state WHERE id = 1").fetchone()),
        }
    finally:
        conn.close()


@pytest.fixture
def fresh_cluster():
    compose_up(hold_ttl=12, demo_faults=1, clean_data=True)
    yield
