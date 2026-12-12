import base64
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import cv2
from openai import OpenAI
from pydantic import BaseModel, Field


class VideoQualityCheck(BaseModel):
    has_third_party_watermark: bool
    watermark_reason: str


class TrimDecision(BaseModel):
    trim_start_sec: float = Field(ge=0.0)
    trim_end_sec: float | None = Field(default=None, ge=0.0)
    trim_reason: str


class TrimBoundaries(BaseModel):
    trim_start_sec: float = Field(ge=0.0)
    trim_end_sec: float | None = Field(default=None, ge=0.0)
    trim_reason: str


class VisualBlurBox(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(ge=0.0, le=1.0)
    h: float = Field(ge=0.0, le=1.0)


class VisualEditPlan(BaseModel):
    action: str
    blur_box: VisualBlurBox | None = None
    crop_bottom_pct: float = Field(default=0.0, ge=0.0, le=0.25)


def detect_trim_boundaries(
    client: OpenAI,
    segments: list[dict],
    total_duration: float,
    report: Callable[[str, str, bool], None] | None = None,
) -> tuple[float, float | None]:
    transcript = "\n".join(
        f"[{float(s.get('start', 0)):.2f}-{float(s.get('end', 0)):.2f}] "
        f"{str(s.get('text', '')).strip()}"
        for s in segments
    )
    with client.beta.chat.completions.stream(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": (
                "Detect post-production rival intro/outro boundaries. Never cut live "
                "bodycam, dashcam, officer debrief, Miranda, or transport audio."
            )},
            {"role": "user", "content": (
                f"Total duration: {total_duration:.2f}\nTimestamped transcript:\n"
                f"{transcript[:22000]}"
            )},
        ],
        response_format=TrimBoundaries,
        temperature=0.0,
    ) as stream:
        content = ""
        for event in stream:
            if event.type == "content.delta":
                content += event.delta
                if report:
                    report("trim", f"OpenAI trim output:\n{content}", False)
        response = stream.get_final_completion()
        if report and content:
            report("trim", f"OpenAI trim output:\n{content}", True)
    decision = response.choices[0].message.parsed
    if decision is None:
        return 0.0, None
    start = max(0.0, min(float(decision.trim_start_sec), 25.0))
    end = float(decision.trim_end_sec) if decision.trim_end_sec is not None else None
    if end is not None and (end >= total_duration - 2.0 or end <= start):
        end = None
    return start, end


def plan_visual_edit(
    client: OpenAI,
    preview_paths: list[Path],
    instruction: str,
) -> VisualEditPlan:
    if not instruction.strip():
        return VisualEditPlan(action="none")
    content = [{"type": "text", "text": (
        "Inspect the screenshots and follow this human edit instruction exactly: "
        f"{instruction}\n"
        "Return action=blur with normalized blur_box for a logo/text overlay, "
        "action=crop_bottom with crop_bottom_pct for text along the bottom, "
        "or action=none. blur_box coordinates are normalized from the top-left."
    )}]
    for preview_path in preview_paths[:3]:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64,"
                + base64.b64encode(Path(preview_path).read_bytes()).decode("ascii"),
                "detail": "high",
            },
        })
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Plan one practical visual edit for YouTube export."},
            {"role": "user", "content": content},
        ],
        response_format=VisualEditPlan,
        temperature=0.0,
    )
    result = response.choices[0].message.parsed
    if result is None:
        raise RuntimeError("OpenAI did not return a visual edit plan")
    if result.action not in ("blur", "crop_bottom", "none"):
        return VisualEditPlan(action="none")
    return result


def _encode_frame(video_path: Path, position: float) -> Path:
    with tempfile.TemporaryDirectory(prefix=".quality-") as temp_dir:
        frame_path = Path(temp_dir) / "frame.jpg"
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError("Could not open video for watermark inspection")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0:
            frame_index = int(frame_count * position)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            raise RuntimeError("Could not extract watermark inspection frame")
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 70],
        )
        if not ok:
            raise RuntimeError("Could not encode watermark inspection frame")
        permanent_path = video_path.parent / f".quality-{int(position * 100)}.jpg"
        permanent_path.write_bytes(encoded.tobytes())
        return permanent_path


def _extract_end_frame(video_path: Path, seconds_from_end: float) -> Path:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open video for closing-frame inspection")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    duration = (frame_count / fps) if fps > 0 else 0.0
    position_seconds = max(0.0, duration - seconds_from_end)
    if frame_count > 0 and fps > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position_seconds * fps))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError("Could not extract closing-frame inspection frame")
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 70],
    )
    if not ok:
        raise RuntimeError("Could not encode closing-frame inspection frame")
    frame_path = video_path.parent / f".quality-end-{int(seconds_from_end)}.jpg"
    frame_path.write_bytes(encoded.tobytes())
    return frame_path


def check_watermark(
    client: OpenAI,
    video_path: Path,
) -> VideoQualityCheck:
    frame_paths = []
    try:
        for position in (0.15, 0.50, 0.85):
            frame_paths.append(_encode_frame(Path(video_path), position))
        content = [
            {
                "type": "text",
                "text": (
                    "Inspect these three frames for third-party YouTube/channel "
                    "watermarks, social media handles, or rival creator brands "
                    "overlaid on the video. Set has_third_party_watermark true only "
                    "for those. Ignore authentic law-enforcement overlays such as "
                    "AXON BODY, WatchGuard, patrol IDs, date/time stamps, and dispatch "
                    "cameras. Return watermark_reason briefly."
                ),
            }
        ]
        for frame_path in frame_paths:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/jpeg;base64,"
                            + base64.b64encode(frame_path.read_bytes()).decode("ascii")
                        ),
                        "detail": "low",
                    },
                }
            )
        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict visual watermark classification gate. "
                        "Only flag third-party creator/channel branding."
                    ),
                },
                {"role": "user", "content": content},
            ],
            response_format=VideoQualityCheck,
            temperature=0.0,
        )
        result = response.choices[0].message.parsed
        if result is None:
            raise RuntimeError("OpenAI did not return a watermark quality result")
        return result
    finally:
        for frame_path in frame_paths:
            frame_path.unlink(missing_ok=True)


def detect_and_apply_trim(
    client: OpenAI,
    raw_video: Path,
    trimmed_video: Path,
    segments: list[dict],
    total_duration: float,
) -> tuple[Path, str]:
    first_segments = [
        segment
        for segment in segments
        if float(segment.get("start", 0.0)) < 30.0
    ]
    last_segments = [
        segment
        for segment in segments
        if float(segment.get("end", 0.0)) > max(0.0, total_duration - 90.0)
    ]

    first_text = "\n".join(
        f"[{float(segment.get('start', 0)):.2f}-{float(segment.get('end', 0)):.2f}] "
        f"{segment.get('text', '').strip()}"
        for segment in first_segments
    )
    last_text = "\n".join(
        f"[{float(segment.get('start', 0)):.2f}-{float(segment.get('end', 0)):.2f}] "
        f"{segment.get('text', '').strip()}"
        for segment in last_segments
    )

    closing_frame_paths = []
    content = [
        {
            "type": "text",
            "text": (
                f"Total duration: {total_duration:.2f} seconds\n"
                "FIRST 30 SECONDS:\n"
                f"{first_text or 'No speech segments'}\n\n"
                "LAST 90 SECONDS:\n"
                f"{last_text or 'No speech segments'}\n\n"
                "The closing frames are from 25 seconds, 12 seconds, and 4 seconds "
                "before the end. Detect silent or music-backed outcome text cards, "
                "verdict screens, channel subscribe end-screens, or post-production "
                "commentary. Never cut live officer debriefs, suspect transport, "
                "Miranda warnings, or on-scene bodycam/dashcam audio."
            ),
        }
    ]
    try:
        for seconds_from_end in (25.0, 12.0, 4.0):
            frame_path = _extract_end_frame(raw_video, seconds_from_end)
            closing_frame_paths.append(frame_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/jpeg;base64,"
                            + base64.b64encode(frame_path.read_bytes()).decode("ascii")
                        ),
                        "detail": "low",
                    },
                }
            )
        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Analyze the timestamped first/last speech and closing frames "
                        "for post-production intros/outros. Set trim_start_sec to the "
                        "seg.end timestamp where third-party narration ends and raw "
                        "incident or officer audio begins, capped at 25.0. Set "
                        "trim_end_sec to seg.start where post-incident analysis, verdict "
                        "summary, outcome text card, or channel outro begins. Return null "
                        "when raw footage runs naturally to the end. Never cut live "
                        "officer debriefs, transport, Miranda warnings, or on-scene audio."
                    ),
                },
                {"role": "user", "content": content},
            ],
            response_format=TrimBoundaries,
            temperature=0.0,
        )
        decision = response.choices[0].message.parsed
    finally:
        for frame_path in closing_frame_paths:
            frame_path.unlink(missing_ok=True)
    if decision is None:
        raise RuntimeError("OpenAI did not return a trim decision")

    trim_start = max(0.0, min(float(decision.trim_start_sec), 25.0))
    candidate_end = (
        float(decision.trim_end_sec)
        if decision.trim_end_sec is not None
        else None
    )
    if (
        candidate_end is not None
        and candidate_end >= total_duration - 2.0
    ):
        candidate_end = None
    trim_end = (
        max(trim_start, min(candidate_end, total_duration))
        if candidate_end is not None
        else None
    )
    reason = (
        decision.trim_reason.strip()
        or "No third-party intro or outro detected"
    )

    if trim_start < 1.0 and trim_end is None:
        return raw_video, "Raw unedited clip"

    intro_removed = trim_start if trim_start >= 1.0 else 0.0
    outro_removed = (
        max(0.0, total_duration - trim_end)
        if trim_end is not None
        else 0.0
    )
    quality_parts = []
    if intro_removed > 0.0:
        quality_parts.append(f"Trimmed {intro_removed:.1f}s intro")
    if outro_removed > 0.0:
        if intro_removed > 0.0:
            quality_parts.append(f"{outro_removed:.1f}s closing analysis")
        else:
            quality_parts.append(
                f"Trimmed {outro_removed:.1f}s closing analysis"
            )
    quality_note = " & ".join(quality_parts) if quality_parts else "Raw unedited clip"
    if reason and reason != "No third-party intro or outro detected":
        quality_note = f"{quality_note} — {reason}"

    duration = (
        (trim_end - trim_start)
        if trim_end is not None
        else (total_duration - trim_start)
    )
    duration = max(0.0, duration)
    if duration <= 0.0:
        return raw_video, quality_note

    trimmed_video.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{trim_start:.3f}",
            "-i",
            str(raw_video),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(trimmed_video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not trimmed_video.exists():
        raise RuntimeError(
            f"FFmpeg smart trim failed: {result.stderr.strip()}"
        )
    return trimmed_video, quality_note
