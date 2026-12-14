import json
import re
import shutil
from pathlib import Path

import channel_registry
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ingest_worker import prepare_draft, render_approved_draft
from channel_registry import get_channel, initialize_channels, load_channels, migrate_legacy_jobs, profile_path


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
CONFIG_DIR = BASE_DIR / "agent_config"

app = FastAPI(title="YouTube Video Approval")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class IngestRequest(BaseModel):
    url: str
    channel_id: str = "airport"


class RenderRequest(BaseModel):
    title: str
    description: str
    narration_script: str
    edit_instruction: str = ""


class ChannelRequest(BaseModel):
    channel: str


def run_ingest_safely(url: str, channel_id: str) -> None:
    try:
        prepare_draft(url, channel_id=channel_id)
    except Exception:
        logger = __import__("logging").getLogger("dashboard")
        logger.exception("Background ingest failed for %s", url)


@app.on_event("startup")
def startup() -> None:
    initialize_channels()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    migrate_legacy_jobs(STAGING_DIR)
    import scout_agent
    scout_agent.initialize_config()


def youtube_video_id(url: str) -> str | None:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None


def scan_jobs() -> dict[str, list[dict]]:
    jobs = {"processing": [], "awaiting_approval": [], "ready": [], "approved": [], "failed": []}
    channels = load_channels()
    folders = (
        (channel_id, folder)
        for channel_id in ("airport", "traffic")
        for folder in sorted((STAGING_DIR / channel_id).glob("*"))
    )
    for channel_id, folder in folders:
        if not folder.is_dir():
            continue
        video_id = folder.name
        meta_path = folder / "meta.json"
        progress_path = folder / "progress.json"
        error_path = folder / "error.json"
        meta = {}
        draft = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        draft_path = folder / "draft_plan.json"
        if draft_path.exists():
            try:
                draft = json.loads(draft_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                draft = {}
        progress = {}
        if progress_path.exists():
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                progress = {}
        error = ""
        if error_path.exists():
            try:
                error = json.loads(error_path.read_text(encoding="utf-8")).get("error", "")
            except json.JSONDecodeError:
                error = "Processing failed"
        state = None
        if error_path.exists():
            state = "failed"
        elif progress_path.exists():
            state = "processing"
        elif (folder / "draft_plan.json").exists() and not (folder / "video.mp4").exists():
            state = "awaiting_approval"
        elif (
            (folder / "video.mp4").exists()
            and meta_path.exists()
            and (folder / "thumbnail.jpg").exists()
            and not (folder / "approved.flag").exists()
        ):
            state = "ready"
        elif (
            (folder / "video.mp4").exists()
            and meta_path.exists()
            and (folder / "approved.flag").exists()
        ):
            state = "approved"
        elif not meta_path.exists():
            if state not in ("processing", "failed"):
                continue
        if state not in jobs:
            continue
        jobs[state].append(
            {
                "video_id": video_id,
                "channel_id": channel_id,
                "badge": channels[channel_id]["badge"],
                "badge_color": channels[channel_id]["badge_color"],
                "state": state,
                "title": meta.get("title", draft.get("title", "Processing")),
                "description": meta.get("description", draft.get("description", "")),
                "tags": meta.get("tags", draft.get("tags", "")),
                "narration_script": draft.get("narration_script", ""),
                "edit_instruction": draft.get("edit_instruction", ""),
                "channel": meta.get("channel", draft.get("channel", "")),
                "progress": progress,
                "error": error,
                "quality_notes": meta.get("quality_notes", "Raw unedited clip"),
                "has_thumbnail": (folder / "thumbnail.jpg").exists(),
                "has_video": (folder / "video.mp4").exists(),
                "can_retry_render": (folder / "draft_plan.json").exists() and (folder / "raw.mp4").exists(),
            }
        )
    return jobs


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"jobs": scan_jobs(), "channels": load_channels(), "profiles": profile_status()},
    )


@app.get("/api/status")
def status():
    return scan_jobs()


@app.post("/api/ingest")
def start_ingest(payload: IngestRequest, background_tasks: BackgroundTasks):
    url = payload.url.strip()
    video_id = youtube_video_id(url)
    if not video_id:
        raise HTTPException(
            status_code=400,
            detail="A single YouTube video URL is required",
        )
    folder = job_folder(payload.channel_id, video_id)
    if folder.exists():
        ready_or_approved = (
            (folder / "meta.json").exists()
            or (folder / "draft_plan.json").exists()
            or (folder / "approved.flag").exists()
        )
        actively_processing = (folder / "progress.json").exists() or (
            (folder / "raw.mp4").exists()
            and not (folder / "video.mp4").exists()
            and not (folder / "error.json").exists()
        )
        if actively_processing or ready_or_approved:
            raise HTTPException(
                status_code=409,
                detail="This YouTube video is already in staging",
            )
        shutil.rmtree(folder)
    background_tasks.add_task(run_ingest_safely, url, payload.channel_id)
    return {"ok": True, "video_id": video_id, "channel_id": payload.channel_id}


def job_folder(channel_id: str, video_id: str) -> Path:
    try:
        get_channel(channel_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise HTTPException(status_code=404, detail="Invalid video ID")
    return STAGING_DIR / channel_id / video_id


@app.post("/api/jobs/{channel_id}/{video_id}/approve")
def approve_job(channel_id: str, video_id: str, background_tasks: BackgroundTasks):
    folder = job_folder(channel_id, video_id)
    if not (
        folder.exists()
        and (folder / "video.mp4").exists()
        and (folder / "meta.json").exists()
        and (folder / "thumbnail.jpg").exists()
    ):
        raise HTTPException(status_code=404, detail="Ready video not found")
    if (folder / "approved.flag").exists() and not (folder / "error.json").exists():
        raise HTTPException(status_code=409, detail="This upload is already approved")
    (folder / "error.json").unlink(missing_ok=True)
    (folder / "upload_attempted.flag").unlink(missing_ok=True)
    (folder / "approved.flag").touch()
    from upload_worker import run_approved_upload
    background_tasks.add_task(run_approved_upload, channel_id, folder)
    return {"ok": True}


@app.post("/api/jobs/{channel_id}/{video_id}/delete")
def delete_job(channel_id: str, video_id: str):
    folder = job_folder(channel_id, video_id)
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    shutil.rmtree(folder)
    return {"ok": True}


def read_json_list(name: str) -> list:
    path = CONFIG_DIR / name
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def write_json_list(name: str, value: list) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIG_DIR / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


@app.post("/api/agents/scout-now")
def scout_now(background_tasks: BackgroundTasks):
    import scout_agent
    background_tasks.add_task(scout_agent.run_scout_once)
    return {"ok": True, "status": "Scout started"}


def profile_status() -> dict:
    result = {}
    for channel_id in ("airport", "traffic"):
        profile = profile_path(channel_id)
        if channel_id == "airport" and not profile.exists() and (channel_registry.BASE_DIR / "chrome_profile").is_dir():
            result[channel_id] = "Migration pending; stop legacy Chrome and restart"
        elif (profile / ".youtube-login-verified").exists():
            result[channel_id] = "Sign-in verified at last login"
        else:
            result[channel_id] = "Profile exists; sign-in unverified" if profile.is_dir() else "Not signed in"
    return result


@app.get("/api/agent-status")
def agent_status():
    jobs = scan_jobs()
    activity = read_json_list("activity_log.json")
    return {
        "awaiting_approval": jobs["awaiting_approval"] + [
            job for job in jobs["failed"] if job["can_retry_render"]
        ],
        "blocked_channels": read_json_list("blocked_channels.json"),
        "activity": sorted(activity, key=lambda item: str(item.get("timestamp", "")), reverse=True)[:100],
        "profiles": profile_status(),
    }


@app.get("/staging/{channel_id}/{video_id}/{filename}")
def staging_file(channel_id: str, video_id: str, filename: str):
    if filename not in ("preview_1.jpg", "preview_2.jpg", "preview_3.jpg",
                        "thumbnail.jpg", "video.mp4"):
        raise HTTPException(status_code=404, detail="File not found")
    path = job_folder(channel_id, video_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    media_type = "image/jpeg" if filename.endswith(".jpg") else "video/mp4"
    return FileResponse(path, media_type=media_type)


@app.post("/api/jobs/{channel_id}/{video_id}/render")
def render_job(channel_id: str, video_id: str, payload: RenderRequest, background_tasks: BackgroundTasks):
    folder = job_folder(channel_id, video_id)
    draft_path = folder / "draft_plan.json"
    if not draft_path.exists():
        raise HTTPException(status_code=404, detail="Awaiting-approval draft not found")
    if not payload.narration_script.strip():
        raise HTTPException(status_code=400, detail="Opening narration is required")
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    draft.update(title=payload.title.strip()[:55], description=payload.description,
                 narration_script=payload.narration_script, edit_instruction=payload.edit_instruction)
    import video_assembly
    video_assembly._atomic_json(draft_path, draft)
    background_tasks.add_task(
        render_approved_draft,
        channel_id,
        video_id,
        payload.title.strip()[:55],
        payload.description,
        payload.narration_script,
        payload.edit_instruction,
    )
    return {"ok": True, "status": "Rendering"}


@app.post("/api/jobs/{channel_id}/{video_id}/reject")
def reject_job(channel_id: str, video_id: str):
    folder = job_folder(channel_id, video_id)
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    shutil.rmtree(folder)
    return {"ok": True}


@app.post("/api/channels/block")
def block_channel(payload: ChannelRequest):
    channel = payload.channel.strip()
    if not channel:
        raise HTTPException(status_code=400, detail="Channel is required")
    channels = read_json_list("blocked_channels.json")
    if channel not in channels:
        channels.append(channel)
        write_json_list("blocked_channels.json", channels)
    return {"ok": True}


@app.post("/api/channels/unblock")
def unblock_channel(payload: ChannelRequest):
    channel = payload.channel.strip()
    channels = [item for item in read_json_list("blocked_channels.json") if item != channel]
    write_json_list("blocked_channels.json", channels)
    return {"ok": True}
