import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

import db


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"

app = FastAPI(title="Code3 Airport Ingest")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.on_event("startup")
def startup() -> None:
    db.init_db()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    load_dotenv(BASE_DIR / ".env")
    timezone_name = os.getenv("TIMEZONE", "America/New_York")
    timezone = ZoneInfo(timezone_name)
    jobs = db.list_jobs()
    counts = db.count_by_status()
    today = datetime.now(timezone).date().isoformat()
    scheduled_today = sum(
        1
        for job in jobs
        if job["status"] in ("SCHEDULED", "PUBLISHED")
        and (job["scheduled_at"] or job["published_at"] or "").startswith(today)
    )
    next_upload = next(
        (
            job["scheduled_at"]
            for job in jobs
            if job["status"] == "SCHEDULED"
            and job["scheduled_at"]
        ),
        None,
    )
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "jobs": jobs,
            "counts": counts,
            "daily_quota": scheduled_today,
            "next_upload": next_upload,
            "today": today,
        },
    )


@app.get("/api/jobs")
def api_jobs():
    return JSONResponse(db.list_jobs())


@app.post("/api/jobs/{dvids_id}/retry")
def retry_job(dvids_id: str):
    if not db.reset_failed(dvids_id):
        raise HTTPException(status_code=404, detail="Failed job not found")
    return {"ok": True}


@app.post("/api/jobs/{dvids_id}/delete")
def delete_job(dvids_id: str):
    staging = STAGING_DIR / dvids_id
    if staging.exists():
        shutil.rmtree(staging)
    if not db.delete_job(dvids_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"ok": True}


@app.get("/staging/{dvids_id}/thumbnail.jpg")
def thumbnail(dvids_id: str):
    path = STAGING_DIR / dvids_id / "thumbnail.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/staging/{dvids_id}/{filename}")
def staging_file(dvids_id: str, filename: str):
    if filename not in {
        f"error_{dvids_id}.png",
        "thumbnail.jpg",
        "meta.json",
    }:
        raise HTTPException(status_code=404, detail="File not found")
    path = STAGING_DIR / dvids_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    media_type = "image/png" if filename.endswith(".png") else "application/json"
    return FileResponse(path, media_type=media_type)
