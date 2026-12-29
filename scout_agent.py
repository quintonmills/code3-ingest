import argparse
import fcntl
import json
import logging
import math
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode

import yt_dlp
import portfolio
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from ingest_worker import prepare_draft
from channel_registry import initialize_channels


BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "agent_config"
SEEN_PATH = CONFIG_DIR / "seen_video_ids.json"
BLOCKED_PATH = CONFIG_DIR / "blocked_channels.json"
ACTIVITY_PATH = CONFIG_DIR / "activity_log.json"
SEARCH_QUERIES = {"airport": "body cam airport", "traffic": "bodycam traffic"}
MIN_SCOUT_DURATION_SECONDS = 10 * 60
MAX_SCOUT_DURATION_SECONDS = 15 * 60
# YouTube filters: view count, uploaded today, duration 4-20 minutes.
SCOUT_SEARCH_FILTER = "CAMSBAgCGAM="

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("scout")


class TopicTriage(BaseModel):
    is_genuine_law_enforcement: bool
    reason: str


def _read_list(path: Path) -> list:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def _write_json(path: Path, value) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            json.dump(value, temp, indent=2)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def initialize_config() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with (CONFIG_DIR / ".activity.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for path in (SEEN_PATH, BLOCKED_PATH, ACTIVITY_PATH):
            if not path.exists():
                _write_json(path, [])
        entries = _read_list(ACTIVITY_PATH)
        changed = False
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid activity log entry")
            message = str(entry.get("message", ""))
            channel_id = entry.get("channel_id") or ("traffic" if message.startswith("[TRAFFIC]") else "airport")
            prefix = f"[{channel_id.upper()}]"
            if entry.get("channel_id") != channel_id or not message.startswith(prefix):
                entry["channel_id"] = channel_id
                if not message.startswith(prefix):
                    entry["message"] = f"{prefix} {message}"
                changed = True
        if changed:
            _write_json(ACTIVITY_PATH, entries)


def append_activity(
    message: str, video_id: str = "", channel: str = "", event_id: str = "",
    channel_id: str = "airport",
) -> None:
    initialize_config()
    with (CONFIG_DIR / ".activity.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        entries = _read_list(ACTIVITY_PATH)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "message": f"[{channel_id.upper()}] {message}",
            "video_id": video_id,
            "channel": channel,
            "channel_id": channel_id,
        }
        if event_id:
            entry["event_id"] = event_id
            entries = [item for item in entries if item.get("event_id") != event_id]
        entries.append(entry)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=CONFIG_DIR, delete=False
            ) as temp:
                temp_path = Path(temp.name)
                json.dump(entries[-1000:], temp, indent=2)
            os.replace(temp_path, ACTIVITY_PATH)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def activity_reporter(video_id: str, channel: str, channel_id: str = "airport") -> Callable[[str, str, bool], None]:
    run_id = uuid.uuid4().hex
    last_write = {}

    def report(key: str, message: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - last_write.get(key, 0) < 0.5:
            return
        append_activity(message, video_id, channel, f"{run_id}:{key}", channel_id)
        last_write[key] = now

    return report


def _valid_duration(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _live_or_upcoming(info: dict) -> bool:
    return bool(info.get("is_live")) or info.get("live_status") in ("is_live", "is_upcoming")


def _triage(
    client: OpenAI, title: str, description: str, channel: str,
    report: Callable[[str, str, bool], None],
    channel_id: str = "airport",
) -> bool:
    niche = {
        "airport": "at an airport, including airport police encounters",
        "traffic": "during a roadside traffic stop, DUI check, or patrol encounter",
    }[channel_id]
    report("triage", "OpenAI triage: waiting for response.", True)
    with client.beta.chat.completions.stream(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": (
                "Determine whether the candidate is genuine POV bodycam or dashcam "
                f"footage {niche}. Accept genuine law enforcement encounters. "
                "Reject documentaries, news reports, narrated compilations, CCTV-only "
                "videos, reenactments, pranks, travel clips, and unrelated entertainment."
            )},
            {"role": "user", "content": (
                f"Title: {title}\nDescription: {description[:3000]}\nChannel: {channel}"
            )},
        ],
        response_format=TopicTriage,
        temperature=0.0,
    ) as stream:
        content = ""
        for event in stream:
            if event.type == "content.delta":
                content += event.delta
                report("triage", f"OpenAI triage output:\n{content}", False)
        response = stream.get_final_completion()
        if content:
            report("triage", f"OpenAI triage output:\n{content}", True)
    result = response.choices[0].message.parsed
    return bool(result and result.is_genuine_law_enforcement)


def run_scout_once() -> dict:
    initialize_config()
    seen = set(str(value) for value in _read_list(SEEN_PATH))
    blocked = set(str(value) for value in _read_list(BLOCKED_PATH))
    channels = initialize_channels()
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        for channel_id in SEARCH_QUERIES:
            append_activity("Scout stopped: OPENAI_API_KEY is not configured.", channel_id=channel_id)
        return {"ok": False, "error": "OPENAI_API_KEY is not configured"}
    client = OpenAI(api_key=api_key)

    options = {
        "extract_flat": True,
        "playlistend": 25,
        "quiet": True,
        "no_warnings": True,
    }
    staged = 0
    errors = {}
    for channel_id, query in SEARCH_QUERIES.items():
        def log(message, video_id="", channel=""):
            append_activity(message, video_id, channel, channel_id=channel_id)
        log("Manual Scout started.")
        try:
            log("Searching YouTube for candidates.")
            search_url = channels[channel_id]["search_url"].rstrip("/") + "/results?" + urlencode(
                {"search_query": query, "sp": SCOUT_SEARCH_FILTER}
            )
            with yt_dlp.YoutubeDL(options) as ydl:
                result = ydl.extract_info(search_url, download=False)
            candidates = [item for item in ((result or {}).get("entries") or []) if item]
            candidates.sort(key=lambda candidate: int(candidate.get("view_count") or 0), reverse=True)
            if portfolio.enabled():
                candidates = candidates[:5]
            log(f"Search returned {len(candidates)} candidate(s).")
        except Exception as exc:
            log(f"Scout search failed: {type(exc).__name__}: {exc}")
            errors[channel_id] = str(exc)
            continue
        channel_staged = 0
        for candidate in candidates:
            video_id = str(candidate.get("id") or "").strip()
            if not video_id or video_id in seen:
                continue
            channel = str(candidate.get("channel") or candidate.get("uploader") or "").strip()
            if channel in blocked or str(candidate.get("channel_id") or "") in blocked:
                continue
            if _live_or_upcoming(candidate):
                log("Candidate skipped: live or upcoming videos have no fixed duration.", video_id, channel)
                continue
            duration = candidate.get("duration")
            if not _valid_duration(duration):
                log("Checking candidate duration in YouTube metadata.", video_id, channel)
                try:
                    with yt_dlp.YoutubeDL({
                        "quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
                    }) as ydl:
                        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
                    if not info or _live_or_upcoming(info):
                        log("Candidate skipped: duration is unavailable or not fixed.", video_id, channel)
                        continue
                    duration = info.get("duration")
                except Exception as exc:
                    log(f"Candidate duration lookup failed: {type(exc).__name__}: {exc}", video_id, channel)
                    continue
            if not _valid_duration(duration):
                log("Candidate skipped: duration is unavailable or invalid.", video_id, channel)
                continue
            if not MIN_SCOUT_DURATION_SECONDS <= duration <= MAX_SCOUT_DURATION_SECONDS:
                log(f"Candidate skipped: duration {duration:g}s is outside the 10:00-15:00 range.", video_id, channel)
                continue
            title = str(candidate.get("title") or "").strip()
            description = str(candidate.get("description") or "").strip()
            log("Triaging one candidate.", video_id, channel)
            report = activity_reporter(video_id, channel, channel_id)
            try:
                accepted = _triage(client, title, description, channel, report, channel_id)
            except Exception as exc:
                log(f"Candidate triage failed: {type(exc).__name__}: {exc}", video_id, channel)
                continue
            if not accepted:
                log("Candidate rejected by topic triage.", video_id, channel)
                continue
            log("Stage 1 draft queued.", video_id, channel)
            try:
                prepare_draft(f"https://www.youtube.com/watch?v={video_id}", channel_id=channel_id, report=report)
            except Exception as exc:
                log(f"Stage 1 draft failed: {type(exc).__name__}: {exc}", video_id, channel)
                continue
            seen.add(video_id)
            _write_json(SEEN_PATH, sorted(seen))
            staged += 1
            channel_staged = 1
            break
        log(f"Manual Scout finished. Staged {channel_staged} candidate(s).")
    return {"ok": not errors, "staged": staged, "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-now", action="store_true")
    args = parser.parse_args()
    if args.run_now:
        print(json.dumps(run_scout_once()))
