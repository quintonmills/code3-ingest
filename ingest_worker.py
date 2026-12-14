import json
import hashlib
import logging
import os
import re
import subprocess
import fcntl
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yt_dlp
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from pydantic import BaseModel, Field

import video_assembly
from channel_registry import channel_tags, get_channel, initialize_channels
import quality_gate


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
PROCESS_LOCK_PATH = BASE_DIR / ".processing.lock"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ingest")

@contextmanager
def exclusive_processing():
    PROCESS_LOCK_PATH.touch(exist_ok=True)
    with PROCESS_LOCK_PATH.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class VideoPackage(BaseModel):
    title: str = Field(max_length=55)
    description: str
    tags: str = Field(max_length=450)
    thumbnail_text: str
    chapters: list[str] = Field(default_factory=list)
    narration_script: str = ""
    trim_start_sec: float = 0.0
    trim_end_sec: float | None = None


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
    report: Callable[[str, str, bool], None] | None = None,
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
    results = []
    for segment in segments:
        if not segment.text.strip():
            continue
        results.append({
            "start": float(segment.start),
            "end": float(segment.end),
            "text": segment.text.strip(),
        })
        if report:
            report("transcription", f"Transcribing: reached {format_timestamp(segment.end)}", False)
    if report:
        report("transcription", f"Transcription finished: {len(results)} segments.", True)
    return results


def generate_package(
    client: OpenAI,
    original_title: str,
    original_description: str,
    transcript: str,
    report: Callable[[str, str, bool], None] | None = None,
    channel_id: str = "airport",
) -> VideoPackage:
    persona_hint = get_channel(channel_id)["persona_hint"]
    if report:
        report("metadata", "OpenAI metadata: waiting for response.", True)
    with client.beta.chat.completions.stream(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Create accurate, high-CTR YouTube metadata from the supplied "
                    "title, description, and timestamped transcript. Never invent facts. "
                    "Title and thumbnail_text must form a two-piece curiosity puzzle: "
                    "do not repeat the same fact or subject. Titles must be declarative "
                    "dramatic statements, never questions, and never end with '?'. "
                    "Use a setup and consequence style. Title must be under 55 characters, "
                    "front-load the person and inciting action, create stakes or surprise, "
                    "and avoid demonetization "
                    "trigger words such as shooting, blood, kill, suicide, terrorist, bomb. "
                    "thumbnail_text must contain exactly 2 to 3 uppercase words creating "
                    "an emotional or curiosity gap. Ban these generic filler words: "
                    "BODYCAM, FOOTAGE, POLICE, AIRPORT, VIDEO, CAUGHT. "
                    "narration_script must be exactly 18 to 24 words in two sentences "
                    "and end with a 3-to-4 word cliffhanger. "
                    f"Target channel niche for all metadata and the cold open: {persona_hint}"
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
    ) as stream:
        content = ""
        for event in stream:
            if event.type == "content.delta":
                content += event.delta
                if report:
                    report("metadata", f"OpenAI metadata output:\n{content}", False)
        response = stream.get_final_completion()
        if report and content:
            report("metadata", f"OpenAI metadata output:\n{content}", True)
    package = response.choices[0].message.parsed
    if package is None:
        raise RuntimeError("OpenAI did not return structured metadata")
    package.title = package.title.strip()[:55].rstrip()
    if "?" in package.title:
        package.title = (
            package.title
            .replace("?", "!")
            .rstrip(" ")
            .rstrip("!")
            + "!"
        )
    banned = {"BODYCAM", "FOOTAGE", "POLICE", "AIRPORT", "VIDEO", "CAUGHT"}
    thumbnail_words = [
        word
        for word in " ".join(package.thumbnail_text.upper().split()).split()
        if word.upper() not in banned
    ]
    if len(thumbnail_words) < 2:
        thumbnail_words = ["HE", "KNOWS"]
    package.thumbnail_text = " ".join(thumbnail_words[:3])
    package.tags = channel_tags(channel_id)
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
        int(frame_count * 0.175),
        int(frame_count * 0.825),
        num=10,
        dtype=int,
    )
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    best_frame = None
    best_face_box = None
    best_face_center_ratio = 0.5
    best_score = -1.0
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        if brightness < 15:
            continue
        laplacian_norm = min(sharpness / 1200.0, 1.0)
        contrast_bonus = min((np.std(gray) / 80.0), 1.0)

        faces = []
        if not face_cascade.empty():
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(24, 24),
            )
        face_bonus = 0.0
        face_box = None
        if len(faces):
            face_box = max(
                faces,
                key=lambda box: int(box[2]) * int(box[3]),
            )
            face_area = int(face_box[2]) * int(face_box[3])
            face_bonus = 1.5 + min(face_area / (gray.shape[0] * gray.shape[1]), 0.25) * 4.0

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        hue = hsv[:, :, 0]
        red_blue_mask = (
            ((hue <= 12) | (hue >= 168))
            | ((hue >= 100) & (hue <= 130))
        )
        emergency_saturation = float(
            np.mean(saturation[red_blue_mask])
            if np.any(red_blue_mask)
            else 0.0
        )
        red_blue_bonus = min(emergency_saturation / 255.0, 1.0) * 0.8

        score = laplacian_norm + contrast_bonus + face_bonus + red_blue_bonus
        if score > best_score:
            best_score = score
            best_frame = frame
            best_face_box = face_box
            if face_box is not None:
                best_face_center_ratio = (
                    (face_box[0] + face_box[2] / 2)
                    / max(frame.shape[1], 1)
                )
    capture.release()
    if best_frame is None:
        raise RuntimeError("No thumbnail frame could be sampled")

    image = Image.fromarray(
        cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
    ).convert("RGB")
    image = image.resize((1280, 720), Image.Resampling.LANCZOS)
    image = ImageEnhance.Contrast(image).enhance(1.18)
    image = ImageEnhance.Color(image).enhance(1.20)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    vignette_left = True
    if best_face_box is not None:
        vignette_left = best_face_center_ratio >= 0.5
    if vignette_left:
        for x in range(520):
            alpha = int(210 * (1 - x / 520))
            draw_overlay.line((x, 0, x, 720), fill=(0, 0, 0, alpha))
    else:
        for x in range(760, 1280):
            alpha = int(210 * ((x - 760) / 520))
            draw_overlay.line((x, 0, x, 720), fill=(0, 0, 0, alpha))
    image = Image.alpha_composite(image.convert("RGBA"), overlay)

    line = " ".join(" ".join(text.upper().split()).split()[:3])
    draw = ImageDraw.Draw(image)
    font_size = 86
    font = bold_font(font_size)
    while font_size > 44:
        font = bold_font(font_size)
        box = draw.textbbox((0, 0), line, font=font, stroke_width=6)
        if box[2] - box[0] <= 760:
            break
        font_size -= 4
    box = draw.textbbox((0, 0), line, font=font, stroke_width=6)
    x = (1280 - (box[2] - box[0])) // 2
    y = (720 - (box[3] - box[1])) // 2
    draw.text(
        (x, y),
        line,
        font=font,
        fill=(255, 215, 0, 255),
        stroke_width=6,
        stroke_fill=(0, 0, 0, 255),
        align="center",
    )
    image.convert("RGB").save(output_path, "JPEG", quality=95)


def _probe_duration(video_path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
        capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        raise RuntimeError("Could not determine raw video duration")
    return float(probe.stdout.strip())


def _extract_preview_screenshots(raw_video: Path, staging: Path) -> None:
    capture = cv2.VideoCapture(str(raw_video))
    if not capture.isOpened():
        raise RuntimeError("Could not open raw video for previews")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    for index, position in enumerate((0.15, 0.50, 0.85), start=1):
        frame_index = int(frame_count * position) if frame_count > 0 else 0
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not extract preview {index}")
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError(f"Could not encode preview {index}")
        (staging / f"preview_{index}.jpg").write_bytes(encoded.tobytes())
    capture.release()


def _prepare_draft(url: str, channel_id: str = "airport", report: Callable[[str, str, bool], None] | None = None) -> None:
    get_channel(channel_id)
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    video_id = match.group(1) if match else ""
    if not video_id:
        raise ValueError("A single YouTube video URL is required")
    staging = STAGING_DIR / channel_id / video_id
    if any((staging / name).exists() for name in ("draft_plan.json", "meta.json", "approved.flag")):
        raise FileExistsError(f"Video {video_id} already exists in {channel_id} staging")
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for name in ("raw.mp4", "video.mp4", "thumbnail.jpg", "meta.json",
                     "approved.flag", "draft_plan.json", "error.json"):
            (staging / name).unlink(missing_ok=True)
        _write_progress(staging, 1, 5, "Inspecting YouTube metadata")
        if report:
            report("inspect", "Loading models and inspecting YouTube metadata.", True)
        whisper, client = _get_runtime_models()
        with yt_dlp.YoutubeDL({
            "quiet": True, "no_warnings": True, "noplaylist": True,
            "skip_download": True,
        }) as ydl:
            info = ydl.extract_info(url, download=False)
        probed_id = str(info.get("id") or video_id).strip()
        if probed_id != video_id:
            raise ValueError("YouTube returned a different video ID")
        original_title = str(info.get("title") or "")
        original_description = str(info.get("description") or "")
        upload_date = str(info.get("upload_date") or "")
        if len(upload_date) == 8:
            upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
        channel = str(info.get("channel") or info.get("uploader") or "")

        _write_progress(staging, 2, 5, "Downloading raw video")
        raw_video = staging / "raw.mp4"
        def download_progress(status: dict) -> None:
            if not report:
                return
            if status.get("status") == "downloading":
                downloaded = status.get("downloaded_bytes") or 0
                total = status.get("total_bytes") or status.get("total_bytes_estimate")
                size = f"{downloaded:,} / {total:,} bytes" if total else f"{downloaded:,} bytes"
                speed = status.get("speed")
                rate = f" at {speed:,.0f} bytes/s" if speed else ""
                report("download", f"Downloading stream: {size}{rate}", False)
            elif status.get("status") == "finished":
                downloaded = status.get("downloaded_bytes") or status.get("total_bytes")
                size = f" ({downloaded:,} bytes)" if downloaded else ""
                report("download", f"Download stream finished{size}; merging or processing if needed.", True)

        if report:
            report("download", "Starting video download.", True)
        with yt_dlp.YoutubeDL({
            "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "merge_output_format": "mp4",
            "outtmpl": str(staging / "raw.%(ext)s"),
            "noplaylist": True, "quiet": True, "no_warnings": True,
            "progress_hooks": [download_progress],
        }) as ydl:
            ydl.extract_info(url, download=True)
        if not raw_video.exists():
            candidates = [p for p in staging.glob("raw.*") if p.suffix.lower() == ".mp4"]
            if candidates:
                candidates[0].rename(raw_video)
        if not raw_video.exists():
            raise RuntimeError("yt-dlp did not create raw.mp4")

        _write_progress(staging, 3, 5, "Extracting inspection screenshots")
        if report:
            report("screenshots", "Extracting inspection screenshots.", True)
        _extract_preview_screenshots(raw_video, staging)
        _write_progress(staging, 4, 5, "Transcribing and drafting metadata")
        if report:
            report("transcription", "Extracting audio and starting transcription.", True)
        timestamped_segments = extract_timestamped_segments(whisper, raw_video, report)
        transcript = "\n".join(
            f"[{format_timestamp(float(s['start']))}] {s['text']}"
            for s in timestamped_segments
        )
        package = generate_package(client, original_title, original_description, transcript, report, channel_id)
        if report:
            report("trim", "OpenAI is analyzing trim boundaries.", True)
        trim_start, trim_end = quality_gate.detect_trim_boundaries(
            client, timestamped_segments, _probe_duration(raw_video), report
        )
        if not package.narration_script:
            raise RuntimeError("OpenAI did not provide an opening narration")
        chapters = package.chapters or ["00:00 Introduction", "02:15 Main footage", "04:30 Details"]
        description = package.description.strip() + "\n\nChapters\n" + "\n".join(chapters) + "\n\nEducational and documentary commentary; not affiliated with any agency."
        tags = channel_tags(channel_id)
        draft = {
            "channel_id": channel_id,
            "title": package.title,
            "description": description,
            "tags": tags,
            "thumbnail_text": package.thumbnail_text,
            "narration_script": package.narration_script,
            "trim_start_sec": trim_start,
            "trim_end_sec": trim_end,
            "channel": channel,
            "source_url": url,
            "upload_date": upload_date,
        }
        (staging / "draft_plan.json").write_text(json.dumps(draft, indent=2), encoding="utf-8")
        (staging / "progress.json").unlink(missing_ok=True)
        logger.info("Prepared approval draft %s", video_id)
        if report:
            report("draft", "Draft ready for approval.", True)
    except Exception as exc:
        (staging / "progress.json").unlink(missing_ok=True)
        _write_error(staging, exc)
        logger.exception("Failed to prepare draft %s", url)
        raise


def prepare_draft(url: str, channel_id: str = "airport", report: Callable[[str, str, bool], None] | None = None) -> None:
    initialize_channels()
    if report:
        report("queue", "Waiting for the processing lock.", True)
    with exclusive_processing():
        _prepare_draft(url, channel_id, report)


def ingest_single_url(url: str) -> None:
    prepare_draft(url)


def _render_approved_draft(
    channel_id: str,
    video_id: str,
    title: str,
    description: str,
    narration_script: str,
    edit_instruction: str,
) -> None:
    get_channel(channel_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid video ID")
    staging = STAGING_DIR / channel_id / video_id
    draft_path = staging / "draft_plan.json"
    if not draft_path.exists():
        raise FileNotFoundError("Approved draft was not found")
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    if draft.get("channel_id", "airport") != channel_id:
        raise ValueError("Draft channel does not match its staging folder")
    raw_video = staging / "raw.mp4"
    if not raw_video.exists():
        raise FileNotFoundError("raw.mp4 is missing")
    try:
        from scout_agent import activity_reporter

        report_activity = activity_reporter(video_id, str(draft.get("channel", "")), channel_id)
        def report(stage: str, message: str, progress: int = 0) -> None:
            report_activity(f"assembly-{stage}", message, progress in (0, 100))
            _write_progress(staging, progress, 100, message)

        (staging / "error.json").unlink(missing_ok=True)
        cache_dir = staging / "assembly"
        cache_dir.mkdir(exist_ok=True)
        stage = "edit"
        video_assembly.log_event(cache_dir, video_id, stage, "started", 0,
                                 "Applying approved trim and visual edit.", report)
        whisper, client = _get_runtime_models()
        duration = _probe_duration(raw_video)
        trim_start = float(draft.get("trim_start_sec") or 0.0)
        trim_end = draft.get("trim_end_sec")
        if trim_end is None:
            trim_end = duration
        trim_duration = max(0.1, float(trim_end) - trim_start)
        trimmed_video = staging / "trimmed.mp4"
        with raw_video.open("rb") as source_file:
            source_hash = hashlib.file_digest(source_file, "sha256").hexdigest()
        source_key = video_assembly._digest({
            "source": source_hash, "trim_start": trim_start,
            "trim_end": trim_end, "edit_instruction": edit_instruction,
        })
        trim_cache = cache_dir / "trim.json"
        cached_trim = video_assembly._cached_json(trim_cache, source_key)
        if trimmed_video.exists() and cached_trim:
            report("edit", "Using cached trimmed and edited footage.")
        else:
            preview_paths = [staging / f"preview_{i}.jpg" for i in range(1, 4)]
            visual_plan = quality_gate.plan_visual_edit(client, preview_paths, edit_instruction)
            _render_visual_edit(raw_video, trimmed_video, trim_start, trim_duration, visual_plan)
            video_assembly._atomic_json(trim_cache, {"key": source_key, "data": True})
        video_assembly.log_event(cache_dir, video_id, stage, "completed", 100,
                                 "Approved trim and visual edit complete.", report)

        final_video = staging / "video.mp4"
        stage = "assembly"
        video_assembly.assemble(
            source=trimmed_video, output=final_video, work=cache_dir,
            model=whisper, client=client, hook=narration_script,
            metadata={"job_id": video_id, "channel_id": channel_id, "title": title,
                      "description": description, "source_channel": draft.get("channel", "")},
            source_key=source_key, report=report,
        )
        stage = "thumbnail"
        video_assembly.log_event(cache_dir, video_id, stage, "started", 0,
                                 "Building thumbnail and metadata.", report)
        build_thumbnail(final_video, staging / "thumbnail.jpg", str(draft.get("thumbnail_text") or ""))
        meta = {
            "channel_id": channel_id,
            "title": title,
            "description": description,
            "tags": channel_tags(channel_id),
            "quality_notes": "Human-approved pre-render draft",
            "channel": draft.get("channel", ""),
            "source_url": draft.get("source_url", ""),
        }
        (staging / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        video_assembly.log_event(cache_dir, video_id, stage, "completed", 100,
                                 "Thumbnail and metadata ready.", report)
        raw_video.unlink(missing_ok=True)
        trimmed_video.unlink(missing_ok=True)
        (staging / "draft_plan.json").unlink(missing_ok=True)
        (staging / "progress.json").unlink(missing_ok=True)
        logger.info("Rendered approved draft %s", video_id)
    except Exception as exc:
        if "stage" in locals() and stage in ("edit", "thumbnail"):
            video_assembly.log_event(cache_dir, video_id, stage, "failed", 0,
                                     f"{type(exc).__name__}: {exc}", report)
        if "report_activity" in locals():
            report_activity("assembly-error", f"Render failed: {type(exc).__name__}: {exc}", True)
        (staging / "progress.json").unlink(missing_ok=True)
        _write_error(staging, exc)
        logger.exception("Failed to render approved draft %s", video_id)
        raise


def _render_visual_edit(raw_video: Path, trimmed_video: Path, trim_start: float,
                        trim_duration: float, visual_plan) -> None:
    vf_parts = []
    action = visual_plan.action
    filter_complex = None
    if action == "blur" and visual_plan.blur_box:
        box = visual_plan.blur_box
        filter_complex = (
            "[0:v]split=2[base][region];"
            f"[region]crop=w='iw*{box.w:.4f}':h='ih*{box.h:.4f}':"
            f"x='iw*{box.x:.4f}':y='ih*{box.y:.4f}',boxblur=18:1[blur];"
            f"[base][blur]overlay=x='main_w*{box.x:.4f}':"
            f"y='main_h*{box.y:.4f}'[v]"
        )
    elif action == "crop_bottom":
        pct = max(0.05, min(float(visual_plan.crop_bottom_pct), 0.25))
        vf_parts.append(
            f"crop=iw:ih*(1-{pct:.4f}):0:0,"
            "scale=1920:1080:force_original_aspect_ratio=increase,"
            "crop=1920:1080:(iw-1920)/2:(ih-1080)/2"
        )
    vf = ",".join(vf_parts)
    command = [
        "ffmpeg", "-y", "-v", "error", "-ss", f"{trim_start:.3f}",
        "-i", str(raw_video), "-t", f"{trim_duration:.3f}",
    ]
    if filter_complex:
        command.extend(["-filter_complex", filter_complex, "-map", "[v]", "-map", "0:a?"])
    else:
        if vf:
            command.extend(["-vf", vf])
        command.extend(["-map", "0:v:0", "-map", "0:a?"])
    temporary = trimmed_video.with_name("trimmed.pending.mp4")
    command.extend([
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-c:a", "aac", "-b:a", "192k", str(temporary),
    ])
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg trim/edit failed: {result.stderr.strip()}")
    os.replace(temporary, trimmed_video)


def render_approved_draft(
    channel_id: str,
    video_id: str,
    title: str,
    description: str,
    narration_script: str,
    edit_instruction: str,
) -> None:
    initialize_channels()
    with exclusive_processing():
        _render_approved_draft(
            channel_id,
            video_id,
            title,
            description,
            narration_script,
            edit_instruction,
        )
