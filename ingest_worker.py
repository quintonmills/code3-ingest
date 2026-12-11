import json
import logging
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yt_dlp
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from pydantic import BaseModel, Field

from intro_builder import build_intro_video
import quality_gate


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ingest")


class VideoPackage(BaseModel):
    title: str = Field(max_length=59)
    description: str
    tags: str = Field(max_length=450)
    thumbnail_text: str
    chapters: list[str] = Field(default_factory=list)


_whisper_model = None
_openai_client = None


def _get_runtime_models():
    global _whisper_model, _openai_client
    load_dotenv(BASE_DIR / ".env")
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        _openai_client = OpenAI(api_key=api_key)
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
        )
    return _whisper_model, _openai_client


def _write_progress(staging: Path, step: int, total: int, message: str) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    logger.info("Progress %d/%d — %s", step, total, message)
    (staging / "progress.json").write_text(
        json.dumps(
            {
                "step": step,
                "total": total,
                "message": message,
                "percent": int(round(step * 100 / total)),
                "status": "processing",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_error(staging: Path, exc: Exception) -> None:
    (staging / "error.json").write_text(
        json.dumps(
            {
                "error": f"{type(exc).__name__}: {exc}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def extract_transcript(model: WhisperModel, video_path: Path) -> str:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return ""

    convert = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if convert.returncode != 0:
        raise RuntimeError(
            f"Could not extract audio for transcription: "
            f"{convert.stderr.decode('utf-8', errors='replace').strip()}"
        )
    if not convert.stdout:
        raise RuntimeError("FFmpeg extracted no audio samples")

    audio = np.frombuffer(convert.stdout, dtype=np.int16).astype(np.float32)
    audio /= 32768.0
    segments, _ = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=True,
    )
    lines = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            lines.append(f"[{format_timestamp(segment.start)}] {text}")
    return "\n".join(lines)


def extract_timestamped_segments(
    model: WhisperModel,
    video_path: Path,
) -> list[dict]:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return []

    convert = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if convert.returncode != 0 or not convert.stdout:
        raise RuntimeError("Could not extract audio for timestamped transcription")

    audio = np.frombuffer(convert.stdout, dtype=np.int16).astype(np.float32)
    audio /= 32768.0
    segments, _ = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=True,
    )
    return [
        {
            "start": float(segment.start),
            "end": float(segment.end),
            "text": segment.text.strip(),
        }
        for segment in segments
        if segment.text.strip()
    ]


def generate_package(
    client: OpenAI,
    original_title: str,
    original_description: str,
    transcript: str,
) -> VideoPackage:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Create accurate YouTube metadata from the supplied title, "
                    "description, and timestamped transcript. Never invent facts."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original title:\n{original_title}\n\n"
                    f"Original description:\n{original_description}\n\n"
                    f"Timestamped transcript:\n{transcript[:22000]}"
                ),
            },
        ],
        response_format=VideoPackage,
        temperature=0.2,
    )
    package = response.choices[0].message.parsed
    if package is None:
        raise RuntimeError("OpenAI did not return structured metadata")
    return package


def bold_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_thumbnail(video_path: Path, output_path: Path, text: str) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open video for thumbnail generation")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError("Video has no readable frames")
    indices = np.linspace(
        int(frame_count * 0.20),
        int(frame_count * 0.80),
        num=6,
        dtype=int,
    )
    best_frame = None
    best_score = -1.0
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        score = sharpness + (255 - abs(brightness - 150))
        if score > best_score:
            best_score = score
            best_frame = frame
    capture.release()
    if best_frame is None:
        raise RuntimeError("No thumbnail frame could be sampled")

    image = Image.fromarray(
        cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
    ).convert("RGB")
    image = image.resize((1280, 720), Image.Resampling.LANCZOS)
    image = ImageEnhance.Contrast(image).enhance(1.15)
    image = ImageEnhance.Color(image).enhance(1.15)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    for x in range(500):
        alpha = int(210 * (1 - x / 500))
        draw_overlay.line((x, 0, x, 720), fill=(0, 0, 0, alpha))
    image = Image.alpha_composite(image.convert("RGBA"), overlay)

    line = " ".join(" ".join(text.upper().split()).split()[:3])
    draw = ImageDraw.Draw(image)
    font_size = 86
    font = bold_font(font_size)
    while font_size > 44:
        font = bold_font(font_size)
        box = draw.textbbox((0, 0), line, font=font, stroke_width=8)
        if box[2] - box[0] <= 760:
            break
        font_size -= 4
    box = draw.textbbox((0, 0), line, font=font, stroke_width=8)
    x = (1280 - (box[2] - box[0])) // 2
    y = (720 - (box[3] - box[1])) // 2
    draw.text(
        (x, y),
        line,
        font=font,
        fill=(255, 255, 255, 255),
        stroke_width=8,
        stroke_fill=(0, 0, 0, 255),
        align="center",
    )
    image.convert("RGB").save(output_path, "JPEG", quality=95)


def ingest_single_url(url: str) -> None:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    video_id = match.group(1) if match else ""
    if not video_id:
        raise ValueError("A single YouTube video URL is required")
    staging = STAGING_DIR / video_id
    staging.mkdir(parents=True)

    try:
        for name in ("raw.mp4", "video.mp4", "thumbnail.jpg", "meta.json", "approved.flag", "error.json", "progress.json"):
            path = staging / name
            if path.exists():
                path.unlink()
        _write_progress(staging, 1, 8, "Inspecting YouTube metadata")
        whisper, client = _get_runtime_models()
        probe_options = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
        }
        with yt_dlp.YoutubeDL(probe_options) as ydl:
            info = ydl.extract_info(url, download=False)

        if str(info.get("id") or "").strip():
            probed_id = str(info.get("id")).strip()
            if probed_id != video_id:
                old_staging = staging
                staging = STAGING_DIR / probed_id
                old_staging.rename(staging)
                video_id = probed_id

        _write_progress(staging, 2, 8, "Downloading raw video")
        raw_video = staging / "raw.mp4"
        output_template = str(staging / "raw.%(ext)s")
        with yt_dlp.YoutubeDL(
            {
                "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
                "merge_output_format": "mp4",
                "outtmpl": output_template,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
            }
        ) as ydl:
            ydl.extract_info(url, download=True)
        if not raw_video.exists():
            matches = list(staging.glob("raw.*"))
            mp4_matches = [path for path in matches if path.suffix.lower() == ".mp4"]
            if mp4_matches:
                mp4_matches[0].rename(raw_video)
        if not raw_video.exists():
            raise RuntimeError("yt-dlp did not create raw.mp4")

        _write_progress(staging, 3, 8, "Checking for third-party watermarks")
        watermark_check = quality_gate.check_watermark(client, raw_video)
        if watermark_check.has_third_party_watermark:
            logger.warning(
                "Rejected third-party watermark: %s",
                watermark_check.watermark_reason,
            )
            import shutil
            shutil.rmtree(staging)
            return

        _write_progress(staging, 4, 8, "Transcribing timestamped audio")
        timestamped_segments = extract_timestamped_segments(whisper, raw_video)

        duration_probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(raw_video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if duration_probe.returncode != 0:
            raise RuntimeError("Could not determine raw video duration")
        total_duration = float(duration_probe.stdout.strip())

        _write_progress(staging, 5, 8, "Detecting intro and outro trims")
        trimmed_video = staging / "trimmed.mp4"
        source_clip, quality_notes = quality_gate.detect_and_apply_trim(
            client,
            raw_video,
            trimmed_video,
            timestamped_segments,
            total_duration,
        )

        original_title = str(info.get("title") or "")
        original_description = str(info.get("description") or "")
        upload_date = str(info.get("upload_date") or "")
        if len(upload_date) == 8 and upload_date.isdigit():
            upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
        channel = str(info.get("channel") or info.get("uploader") or "")

        final_video = staging / "video.mp4"
        _write_progress(staging, 6, 8, "Building 10-second cold open")
        build_intro_video(
            raw_video=source_clip,
            final_video=final_video,
            title=original_title,
            caption=original_description,
            date=upload_date,
            unit=channel,
            client=client,
            progress_callback=lambda step, total, message: _write_progress(
                staging, step, total, message
            ),
        )
        raw_video.unlink(missing_ok=True)
        if source_clip != raw_video:
            source_clip.unlink(missing_ok=True)
        trimmed_video.unlink(missing_ok=True)

        _write_progress(staging, 7, 8, "Transcribing and generating metadata")
        transcript = extract_transcript(whisper, final_video)
        package = generate_package(
            client,
            original_title,
            original_description,
            transcript,
        )
        chapters = package.chapters or [
            "00:00 Introduction",
            "02:15 Main footage",
            "04:30 Details",
        ]
        description = package.description.strip() + "\n\nChapters\n" + "\n".join(chapters)
        tags = ", ".join(tag.strip() for tag in package.tags.split(",") if tag.strip())
        if len(tags) > 450:
            tags = tags[:447].rsplit(",", 1)[0].rstrip(", ")

        _write_progress(staging, 8, 8, "Building thumbnail and preparing preview")
        build_thumbnail(final_video, staging / "thumbnail.jpg", package.thumbnail_text)
        (staging / "meta.json").write_text(
            json.dumps(
                {
                    "title": package.title,
                    "description": description,
                    "tags": tags,
                    "quality_notes": quality_notes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (staging / "progress.json").unlink(missing_ok=True)
        logger.info("Prepared video %s for preview", video_id)
    except Exception as exc:
        for raw in staging.glob("raw.*"):
            raw.unlink(missing_ok=True)
        (staging / "trimmed.mp4").unlink(missing_ok=True)
        (staging / "progress.json").unlink(missing_ok=True)
        _write_error(staging, exc)
        logger.exception("Failed to process %s", url)
        raise
