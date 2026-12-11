import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "queue.db"
_write_lock = threading.Lock()


@contextmanager
def connect(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=30000")
    try:
        yield con
    finally:
        con.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with _write_lock:
        with connect(db_path) as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    dvids_id TEXT PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    title TEXT,
                    description TEXT,
                    tags TEXT,
                    thumbnail_text TEXT,
                    duration REAL,
                    caption TEXT,
                    transcript TEXT,
                    location TEXT,
                    date TEXT,
                    unit TEXT,
                    status TEXT NOT NULL DEFAULT 'PENDING_DISCOVERY',
                    scheduled_at TEXT,
                    published_at TEXT,
                    youtube_url TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
                CREATE INDEX IF NOT EXISTS idx_jobs_scheduled_at ON jobs(scheduled_at);
                """
            )
            con.commit()


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def has_dvids_id(dvids_id: str, db_path: Path = DB_PATH) -> bool:
    with connect(db_path) as con:
        row = con.execute(
            "SELECT 1 FROM jobs WHERE dvids_id = ?", (dvids_id,)
        ).fetchone()
        return row is not None


def insert_discovery_job(
    dvids_id: str,
    source_url: str,
    duration: Optional[float] = None,
    caption: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> bool:
    now = _now()
    with _write_lock:
        with connect(db_path) as con:
            cur = con.execute(
                """
                INSERT OR IGNORE INTO jobs
                    (dvids_id, source_url, duration, caption, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'DISCOVERED', ?, ?)
                """,
                (dvids_id, source_url, duration, caption, now, now),
            )
            con.commit()
            return cur.rowcount == 1


def update_packaged_job(dvids_id: str, values: dict, db_path: Path = DB_PATH) -> None:
    allowed = {
        "title",
        "description",
        "tags",
        "thumbnail_text",
        "duration",
        "caption",
        "transcript",
        "location",
        "date",
        "unit",
        "status",
        "error",
        "scheduled_at",
        "published_at",
        "youtube_url",
    }
    fields = {key: value for key, value in values.items() if key in allowed}
    if not fields:
        return
    fields["updated_at"] = _now()
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with _write_lock:
        with connect(db_path) as con:
            con.execute(
                f"UPDATE jobs SET {assignments} WHERE dvids_id = ?",
                [*fields.values(), dvids_id],
            )
            con.commit()


def mark_failed(dvids_id: str, error: str, db_path: Path = DB_PATH) -> None:
    update_packaged_job(
        dvids_id,
        {"status": "FAILED", "error": error[:8000]},
        db_path,
    )


def get_job(dvids_id: str, db_path: Path = DB_PATH) -> Optional[dict]:
    with connect(db_path) as con:
        row = con.execute(
            "SELECT * FROM jobs WHERE dvids_id = ?", (dvids_id,)
        ).fetchone()
        return dict(row) if row else None


def list_jobs(db_path: Path = DB_PATH) -> list[dict]:
    with connect(db_path) as con:
        rows = con.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def count_by_status(db_path: Path = DB_PATH) -> dict[str, int]:
    with connect(db_path) as con:
        rows = con.execute(
            "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
        ).fetchall()
    return {row["status"]: row["count"] for row in rows}


def claim_pending_upload(db_path: Path = DB_PATH) -> Optional[dict]:
    with _write_lock:
        with connect(db_path) as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'PENDING_UPLOAD'
                ORDER BY created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                con.commit()
                return None
            now = _now()
            con.execute(
                "UPDATE jobs SET status = 'UPLOADING', updated_at = ? WHERE dvids_id = ?",
                (now, row["dvids_id"]),
            )
            con.commit()
            job = dict(row)
            job["status"] = "UPLOADING"
            return job


def reset_failed(dvids_id: str, db_path: Path = DB_PATH) -> bool:
    with _write_lock:
        with connect(db_path) as con:
            cur = con.execute(
                """
                UPDATE jobs
                SET status = 'PENDING_UPLOAD', error = NULL, updated_at = ?
                WHERE dvids_id = ? AND status = 'FAILED'
                """,
                (_now(), dvids_id),
            )
            con.commit()
            return cur.rowcount == 1


def delete_job(dvids_id: str, db_path: Path = DB_PATH) -> bool:
    with _write_lock:
        with connect(db_path) as con:
            cur = con.execute(
                "DELETE FROM jobs WHERE dvids_id = ?", (dvids_id,)
            )
            con.commit()
            return cur.rowcount == 1


def mark_scheduled(
    dvids_id: str,
    scheduled_at: str,
    youtube_url: str,
    db_path: Path = DB_PATH,
) -> None:
    update_packaged_job(
        dvids_id,
        {
            "status": "SCHEDULED",
            "scheduled_at": scheduled_at,
            "youtube_url": youtube_url,
            "error": None,
        },
        db_path,
    )


def has_daily_scheduled_or_published(
    calendar_date: str,
    db_path: Path = DB_PATH,
) -> bool:
    with connect(db_path) as con:
        row = con.execute(
            """
            SELECT 1 FROM jobs
            WHERE status IN ('SCHEDULED', 'PUBLISHED')
              AND substr(COALESCE(scheduled_at, published_at, ''), 1, 10) = ?
            LIMIT 1
            """,
            (calendar_date,),
        ).fetchone()
        return row is not None

