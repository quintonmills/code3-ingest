import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yt_dlp
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
from pydantic import BaseModel, Field

import db
from intro_builder import build_intro_video
from search_provider import AirportSearchProvider


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
LOG_DIR = BASE_DIR / "logs"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ingest")


class VideoPackage(BaseModel):
    title: str = Field(max_length=59)
    description: str
    tags: str = Field(max_length=450)
    thumbnail_text: str
    location: str = "Location not provided"
    date: str = "Date not provided"
    unit: str = "Originating DVIDS unit"
    chapters: list[str] = Field(default_factory=list)


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs}"


def extract_transcript(model: WhisperModel, audio_or_video: Path) -> tuple[str, list[dict]]:
    segments, _ = model.transcribe(
        str(audio_or_video),
        beam_size=5,
        vad_filter=True,
    )
    items = []
    lines = []
    for segment in segments:
        item = {
            "start": float(segment.start),
            "end": float(segment.end),
            "text": segment.text.strip(),
        }
        if item["text"]:
            items.append(item)
            lines.append(f"[{format_timestamp(item['start'])}] {item['text']}")
    return "\n".join(lines), items


def yt_dlp_options(output_template: str) -> dict:
    return {
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "restrictfilenames": True,
        "noplaylist": True,
        "concurrent_fragment_downloads": int(
            os.getenv("YT_DLP_CONCURRENT_FRAGMENTS", "4")
        ),
        "quiet": True,
        "no_warnings": True,
        "http_headers": {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept-Language": "en-US,en;q=0.9",
        },
    }


def metadata_duration(url: str) -> tuple[dict, float | None]:
    with yt_dlp.YoutubeDL(
        {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
        }
    ) as ydl:
        info = ydl.extract_info(url, download=False)
        duration = info.get("duration")
        return info, float(duration) if duration is not None else None


def download_video(url: str, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    template = str(destination / "video.%(ext)s")
    with yt_dlp.YoutubeDL(yt_dlp_options(template)) as ydl:
        info = ydl.extract_info(url, download=True)
        requested = info.get("requested_downloads") or []
        for item in requested:
            filepath = item.get("filepath")
            if filepath:
                candidate = Path(filepath)
                if candidate.exists():
                    return candidate
    candidates = sorted(destination.glob("video.*"))
    mp4_candidates = [path for path in candidates if path.suffix.lower() == ".mp4"]
    if mp4_candidates:
        return mp4_candidates[0]
    if candidates:
        return candidates[0]
    raise FileNotFoundError("yt-dlp did not produce a video file")


def bold_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_thumbnail(video_path: Path, output_path: Path, thumbnail_text: str) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open downloaded video for thumbnail generation")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if frame_count <= 0:
        capture.release()
        raise RuntimeError("Downloaded video has no readable frames")

    duration_frames = frame_count
    start = int(duration_frames * 0.20)
    end = int(duration_frames * 0.80)
    sample_indices = np.linspace(start, end, num=6, dtype=int)
    best_frame = None
    best_score = -1.0
    for index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        normalized_brightness = 255 - abs(brightness - 150)
        score = sharpness + normalized_brightness
        if score > best_score:
            best_score = score
            best_frame = frame
    capture.release()
    if best_frame is None:
        raise RuntimeError("No thumbnail frames could be sampled")

    frame = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(frame).convert("RGB")
    pil = pil.resize((1280, 720), Image.Resampling.LANCZOS)
    pil = ImageEnhance.Contrast(pil).enhance(1.15)
    pil = ImageEnhance.Color(pil).enhance(1.15)

    overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for x in range(500):
        alpha = int(210 * (1 - x / 500))
        draw.line((x, 0, x, 720), fill=(0, 0, 0, alpha))
    glow = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse((35, 80, 330, 375), fill=(255, 25, 25, 70))
    glow_draw.ellipse((950, 410, 1240, 700), fill=(25, 80, 255, 55))
    glow = glow.filter(ImageFilter.GaussianBlur(45))
    composed = Image.alpha_composite(pil.convert("RGBA"), glow)
    composed = Image.alpha_composite(composed, overlay)

    text_words = thumbnail_text.upper().split()
    text = " ".join(text_words[:3])
    words = text.split()
    if len(words) <= 3:
        lines = [text]
    else:
        midpoint = (len(words) + 1) // 2
        lines = [" ".join(words[:midpoint]), " ".join(words[midpoint:])]

    text_draw = ImageDraw.Draw(composed)
    font_size = 86
    while font_size > 44:
        font = bold_font(font_size)
        widths = [text_draw.textbbox((0, 0), line, font=font, stroke_width=8)[2] for line in lines]
        if max(widths) <= 760:
            break
        font_size -= 4
    font = bold_font(font_size)
    line_height = font_size + 12
    total_height = len(lines) * line_height
    y = (720 - total_height) // 2
    for line in lines:
        box = text_draw.textbbox((0, 0), line, font=font, stroke_width=8)
        width = box[2] - box[0]
        x = (1280 - width) // 2
        text_draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=8,
            stroke_fill=(0, 0, 0, 255),
            align="center",
        )
        y += line_height

    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(output_path, "JPEG", quality=95)


def generate_package(
    client: OpenAI,
    caption: str,
    title_hint: str,
    transcript: str,
    duration: float,
    source_url: str,
) -> VideoPackage:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a factual aviation-law-enforcement editor. Produce accurate, "
                    "public-domain-safe YouTube metadata. Never invent names, locations, "
                    "charges, injuries, or outcomes. Keep titles under 60 characters and "
                    "tags under 450 characters. Avoid inflammatory or demonetization-risk "
                    "words. Airport-related context must come only from the supplied caption "
                    "and transcript."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Official DVIDS title: " + title_hint + "\n"
                    "Official DVIDS caption:\n" + caption + "\n"
                    "DVIDS source: " + source_url + "\n"
                    "Video duration seconds: " + str(int(duration)) + "\n"
                    "Timestamped Whisper transcript:\n" + transcript[:22000]
                ),
            },
        ],
        response_format=VideoPackage,
        temperature=0.2,
    )
    package = response.choices[0].message.parsed
    if package is None:
        raise RuntimeError("OpenAI did not return structured package content")
    return package


def ensure_mp4(video_path: Path) -> Path:
    if video_path.suffix.lower() == ".mp4":
        return video_path
    mp4_path = video_path.with_suffix(".mp4")
    os.system(
        f"ffmpeg -y -loglevel error -i {str(video_path)!r} "
        f"-c:v copy -c:a copy {str(mp4_path)!r}"
    )
    if mp4_path.exists():
        return mp4_path
    raise RuntimeError("Downloaded video could not be converted to MP4")


def process_candidate(candidate: dict, whisper: WhisperModel, client: OpenAI) -> None:
    dvids_id = candidate["dvids_id"]
    staging = STAGING_DIR / dvids_id
    staging.mkdir(parents=True, exist_ok=True)
    try:
        if db.has_dvids_id(dvids_id):
            return

        db.insert_discovery_job(
            dvids_id,
            candidate["url"],
            caption=candidate.get("description", ""),
        )
        info, duration = metadata_duration(candidate["url"])
        if duration is None:
            db.mark_failed(dvids_id, "Duration metadata unavailable")
            return
        if duration < 480 or duration > 720:
            db.mark_failed(
                dvids_id,
                f"Rejected duration: {duration:.0f} seconds; expected 480-720 seconds",
            )
            return

        db.update_packaged_job(dvids_id, {"duration": duration})
        video_path = download_video(candidate["url"], staging)
        video_path = ensure_mp4(video_path)
        final_video = staging / "video.mp4"
        raw_video = video_path

        official_caption = candidate.get("description") or info.get("description") or ""
        candidate_title = candidate.get("title") or info.get("title") or f"DVIDS {dvids_id}"
        upload_date = info.get("upload_date") or candidate.get("date") or ""
        if len(upload_date) == 8 and upload_date.isdigit():
            upload_date = (
                f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
            )
        unit = (
            candidate.get("unit")
            or info.get("uploader")
            or info.get("creator")
            or "Originating DVIDS unit"
        )

        try:
            video_path = build_intro_video(
                raw_video=raw_video,
                final_video=final_video,
                title=candidate_title,
                caption=official_caption,
                date=upload_date,
                unit=unit,
                client=client,
            )
        except Exception as intro_error:
            logger.exception(
                "Intro builder failed for %s; using raw video fallback",
                dvids_id,
            )
            if raw_video.resolve() != final_video.resolve():
                if final_video.exists():
                    final_video.unlink()
                raw_video.replace(final_video)
            video_path = final_video

        if raw_video.exists() and raw_video.resolve() != final_video.resolve():
            raw_video.unlink()
        if final_video.exists():
            video_path = final_video

        transcript, _ = extract_transcript(whisper, video_path)
        package = generate_package(
            client,
            official_caption,
            candidate.get("title") or info.get("title") or f"DVIDS {dvids_id}",
            transcript,
            duration,
            candidate["url"],
        )

        chapter_lines = []
        for chapter in package.chapters:
            chapter_lines.append(chapter)
        if not chapter_lines:
            chapter_lines = [
                "00:00 Incident footage",
                format_timestamp(duration * 0.33) + " Security checkpoint",
                format_timestamp(duration * 0.66) + " On-site documentation",
            ]

        description = (
            package.description.strip()
            + "\n\n"
            + "Location: "
            + package.location
            + "\nDate: "
            + package.date
            + "\nSource unit: "
            + package.unit
            + "\nOrigin: "
            + candidate["url"]
            + "\n\nChapters\n"
            + "\n".join(chapter_lines)
            + "\n\nPublic Domain: This footage is provided by the U.S. Department of Defense "
            "and is in the public domain."
        )
        tags = ", ".join(
            tag.strip() for tag in package.tags.split(",") if tag.strip()
        )
        if len(tags) > 450:
            tags = tags[:447].rsplit(",", 1)[0].rstrip(", ")

        build_thumbnail(video_path, staging / "thumbnail.jpg", package.thumbnail_text)
        meta = {
            "dvids_id": dvids_id,
            "source_url": candidate["url"],
            "title": package.title,
            "description": description,
            "tags": tags,
            "thumbnail_text": package.thumbnail_text,
            "duration": duration,
            "caption": official_caption,
            "location": package.location,
            "date": package.date,
            "unit": package.unit,
        }
        (staging / "meta.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        db.update_packaged_job(
            dvids_id,
            {
                "title": package.title,
                "description": description,
                "tags": tags,
                "thumbnail_text": package.thumbnail_text,
                "duration": duration,
                "caption": official_caption,
                "transcript": transcript,
                "location": package.location,
                "date": package.date,
                "unit": package.unit,
                "status": "PENDING_UPLOAD",
                "error": None,
            },
        )
        logger.info("Packaged airport video %s (%s seconds)", dvids_id, int(duration))
    except Exception as exc:
        logger.exception("Failed to ingest %s", dvids_id)
        db.mark_failed(dvids_id, f"{type(exc).__name__}: {exc}")


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    db.init_db()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY is not configured")
        return
    client = OpenAI(api_key=api_key)

    whisper_name = os.getenv("WHISPER_MODEL", "base")
    logger.info("Loading faster-whisper model: %s", whisper_name)
    whisper = WhisperModel(
        whisper_name,
        device="cpu",
        compute_type="int8",
    )
    provider = AirportSearchProvider(logger)
    poll_seconds = max(30, int(os.getenv("POLL_INTERVAL_SECONDS", "180")))

    while True:
        try:
            candidates = provider.fetch_candidate_videos()
            for candidate in candidates:
                if db.has_dvids_id(candidate["dvids_id"]):
                    continue
                process_candidate(candidate, whisper, client)
                time.sleep(2)
            if not candidates:
                logger.info("No new airport videos found")
        except Exception:
            logger.exception("Unexpected ingest worker error")
        time.sleep(poll_seconds)


if __name__ == "__main__":
    main()
