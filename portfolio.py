import logging
import os
import sqlite3
import threading
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qs, urlsplit


logger = logging.getLogger(__name__)
MAX_DURATION_SECONDS = 20 * 60
MAX_SOURCE_BYTES = 500 * 1024 * 1024
DAILY_START_LIMIT = 3
_work_lock = threading.Lock()
_rate_lock = threading.Lock()
_requests: deque[float] = deque()


def enabled() -> bool:
    return os.getenv("PORTFOLIO_MODE") == "1"


def canonical_youtube_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or parts.username or parts.password or parts.port:
            raise ValueError
        host = (parts.hostname or "").lower()
        if host in ("youtube.com", "www.youtube.com", "m.youtube.com") and parts.path == "/watch":
            values = parse_qs(parts.query).get("v", [])
            video_id = values[0] if len(values) == 1 else ""
        elif host in ("youtu.be", "www.youtu.be"):
            video_id = parts.path.removeprefix("/")
        else:
            raise ValueError
    except ValueError as exc:
        raise ValueError("A valid YouTube video URL is required") from exc
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("A valid YouTube video URL is required")
    return f"https://www.youtube.com/watch?v={video_id}"


def initialize_quota() -> None:
    path = Path(os.environ["PORTFOLIO_QUOTA_DB"])
    if not path.parent.is_dir():
        raise RuntimeError("The portfolio quota disk is not mounted")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS starts (day TEXT PRIMARY KEY, count INTEGER NOT NULL)")


def reserve_start(kind: str = "start") -> bool:
    path = Path(os.environ["PORTFOLIO_QUOTA_DB"])
    day = f"{datetime.now(timezone.utc).date().isoformat()}:{kind}"
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO starts (day, count) VALUES (?, 0)", (day,))
        result = db.execute(
            "UPDATE starts SET count = count + 1 WHERE day = ? AND count < ?",
            (day, DAILY_START_LIMIT),
        )
        return result.rowcount == 1


def allow_mutation() -> bool:
    now = monotonic()
    with _rate_lock:
        while _requests and _requests[0] <= now - 60:
            _requests.popleft()
        if len(_requests) >= 30:
            return False
        _requests.append(now)
        return True


def acquire_work() -> bool:
    return _work_lock.acquire(blocking=False)


def release_work() -> None:
    _work_lock.release()


def run_work(func, *args) -> None:
    try:
        func(*args)
    except Exception:
        logger.exception("Portfolio background task failed")
    finally:
        release_work()
