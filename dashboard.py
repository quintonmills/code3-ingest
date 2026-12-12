import json
import re
import shutil
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ingest_worker import ingest_single_url


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"

app = FastAPI(title="YouTube Video Approval")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class IngestRequest(BaseModel):
    url: str


def run_ingest_safely(url: str) -> None:
    try:
        ingest_single_url(url)
    except Exception:
        logger = __import__("logging").getLogger("dashboard")
        logger.exception("Background ingest failed for %s", url)


@app.on_event("startup")
def startup() -> None:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)


def youtube_video_id(url: str) -> str | None:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None


def scan_jobs() -> dict[str, list[dict]]:
    jobs = {"processing": [], "ready": [], "approved": [], "failed": []}
    for folder in sorted(STAGING_DIR.iterdir(), key=lambda path: path.name):
        if not folder.is_dir():
            continue
        video_id = folder.name
        meta_path = folder / "meta.json"
        progress_path = folder / "progress.json"
        error_path = folder / "error.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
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
                "title": meta.get("title", "Processing"),
                "description": meta.get("description", ""),
                "tags": meta.get("tags", ""),
                "progress": progress,
                "error": error,
                "quality_notes": meta.get("quality_notes", "Raw unedited clip"),
                "has_thumbnail": (folder / "thumbnail.jpg").exists(),
                "has_video": (folder / "video.mp4").exists(),
            }
        )
    return jobs


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"jobs": scan_jobs()},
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
    folder = STAGING_DIR / video_id
    if folder.exists():
        if (
            (folder / "error.json").exists()
            or (folder / "progress.json").exists()
        ):
            shutil.rmtree(folder)
        elif (
            (folder / "raw.mp4").exists()
            and not (folder / "video.mp4").exists()
        ):
            raise HTTPException(
                status_code=409,
                detail="This video is actively processing",
            )
        ready_or_approved = (
            (folder / "meta.json").exists()
            or (folder / "approved.flag").exists()
        )
        actively_processing = (
            (folder / "raw.mp4").exists()
            and not (folder / "video.mp4").exists()
        )
        if actively_processing or ready_or_approved:
            raise HTTPException(
                status_code=409,
                detail="This YouTube video is already in staging",
            )
        shutil.rmtree(folder)
    background_tasks.add_task(run_ingest_safely, url)
    return {"ok": True, "video_id": video_id}


@app.get("/staging/{video_id}/video.mp4")
def preview_video(video_id: str):
    path = STAGING_DIR / video_id / "video.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/staging/{video_id}/thumbnail.jpg")
def preview_thumbnail(video_id: str):
    path = STAGING_DIR / video_id / "thumbnail.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/jobs/{video_id}/approve")
def approve_job(video_id: str):
    folder = STAGING_DIR / video_id
    if not (
        folder.exists()
        and (folder / "video.mp4").exists()
        and (folder / "meta.json").exists()
    ):
        raise HTTPException(status_code=404, detail="Ready video not found")
    (folder / "approved.flag").touch()
    return {"ok": True}


@app.post("/api/jobs/{video_id}/delete")
def delete_job(video_id: str):
    folder = STAGING_DIR / video_id
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    shutil.rmtree(folder)
    return {"ok": True}
