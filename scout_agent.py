import argparse
import json
import logging
import os
from pathlib import Path

import yt_dlp
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from ingest_worker import prepare_draft


BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "agent_config"
SEEN_PATH = CONFIG_DIR / "seen_video_ids.json"
BLOCKED_PATH = CONFIG_DIR / "blocked_channels.json"
ACTIVITY_PATH = CONFIG_DIR / "activity_log.json"
SEARCH_URL = (
    "https://www.youtube.com/results?"
    "search_query=airport%20body%20cam&sp=CAISAhAB"
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("scout")


class AirportTriage(BaseModel):
    is_genuine_airport_law_enforcement: bool
    reason: str


def _read_list(path: Path) -> list:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def initialize_config() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (SEEN_PATH, BLOCKED_PATH, ACTIVITY_PATH):
        if not path.exists():
            _write_json(path, [])


def append_activity(message: str, video_id: str = "", channel: str = "") -> None:
    initialize_config()
    entries = _read_list(ACTIVITY_PATH)
    from datetime import datetime, timezone
    entries.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "message": message,
        "video_id": video_id,
        "channel": channel,
    })
    _write_json(ACTIVITY_PATH, entries[-1000:])


def _triage(client: OpenAI, title: str, description: str, channel: str) -> bool:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": (
                "Determine whether the candidate is genuine POV bodycam or dashcam "
                "footage at an airport. Accept encounters involving lawful arrests "
                "or citations for trespass after warning or disorderly conduct. "
                "Reject documentaries, news reports, narrated compilations, CCTV-only "
                "videos, reenactments, pranks, travel clips, TSA screening footage "
                "without an arrest encounter, and unrelated aviation entertainment."
            )},
            {"role": "user", "content": (
                f"Title: {title}\nDescription: {description[:3000]}\nChannel: {channel}"
            )},
        ],
        response_format=AirportTriage,
        temperature=0.0,
    )
    result = response.choices[0].message.parsed
    return bool(result and result.is_genuine_airport_law_enforcement)


def run_scout_once() -> dict:
    initialize_config()
    seen = set(str(value) for value in _read_list(SEEN_PATH))
    blocked = set(str(value) for value in _read_list(BLOCKED_PATH))
    append_activity("Manual Scout started.")
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        append_activity("Scout stopped: OPENAI_API_KEY is not configured.")
        return {"ok": False, "error": "OPENAI_API_KEY is not configured"}
    client = OpenAI(api_key=api_key)

    options = {
        "extract_flat": True,
        "playlistend": 25,
        "quiet": True,
        "no_warnings": True,
    }
    candidates = []
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            result = ydl.extract_info(SEARCH_URL, download=False)
        candidates = list((result or {}).get("entries") or [])
        candidates.sort(
            key=lambda candidate: int(candidate.get("view_count") or 0),
            reverse=True,
        )
    except Exception as exc:
        append_activity(f"Scout search failed: {type(exc).__name__}: {exc}")
        return {"ok": False, "error": str(exc)}

    staged = 0
    for candidate in candidates:
        if staged >= 2:
            break
        video_id = str(candidate.get("id") or "").strip()
        if not video_id or video_id in seen:
            continue
        channel = str(candidate.get("channel") or candidate.get("uploader") or "").strip()
        if channel in blocked:
            continue
        title = str(candidate.get("title") or "").strip()
        description = str(candidate.get("description") or "").strip()
        append_activity("Triaging one candidate.", video_id, channel)
        if not _triage(client, title, description, channel):
            append_activity("Candidate rejected by topic triage.", video_id, channel)
            continue
        url = candidate.get("url") or f"https://www.youtube.com/watch?v={video_id}"
        seen.add(video_id)
        _write_json(SEEN_PATH, sorted(seen))
        append_activity("Stage 1 draft queued.", video_id, channel)
        try:
            prepare_draft(url)
        except Exception as exc:
            append_activity(
                f"Stage 1 draft failed: {type(exc).__name__}: {exc}",
                video_id,
                channel,
            )
            continue
        staged += 1
    append_activity(f"Manual Scout finished. Staged {staged} candidate(s).")
    return {"ok": True, "staged": staged}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-now", action="store_true")
    args = parser.parse_args()
    if args.run_now:
        print(json.dumps(run_scout_once()))
