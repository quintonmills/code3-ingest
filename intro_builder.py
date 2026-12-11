import base64
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
from openai import OpenAI
from pydantic import BaseModel, Field


logger = logging.getLogger("intro")


class ColdOpenScript(BaseModel):
    script: str = Field(
        description="One 20-to-26-word documentary cold open with two sentences."
    )


def _normalize_cold_open(script: str) -> str:
    script = " ".join(script.strip().split())
    script = re.sub(r"\s+", " ", script)
    words = script.split()
    if script.endswith("?") and 20 <= len(words) <= 26:
        return script

    sentences = re.split(r"(?<=[.!?])\s+", script)
    question = "What happens next?"
    if len(sentences) >= 2:
        first = sentences[0].rstrip(".!?")
        second = " ".join(sentences[1:]).rstrip(".!?")
        first_words = first.split()
        if len(first_words) > 17:
            first_words = first_words[:17]
            first = " ".join(first_words)
        available = max(
            2,
            24 - len(first_words) - len(question.split()),
        )
        second_prefix = " ".join(second.split()[:available]).rstrip(".!?")
        normalized = f"{first}. {second_prefix}".strip()
    else:
        prefix = " ".join(words[:17])
        normalized = f"{prefix}"

    normalized = " ".join(normalized.split())
    if len(normalized.split()) > 26:
        normalized_words = normalized.split()
        normalized = " ".join(normalized_words[:23])
    normalized = normalized.rstrip(".!?")
    normalized = re.sub(r"\s+What happens next\?", "", normalized, flags=re.I)
    normalized = normalized.rstrip(".!?") + ". What happens next?"
    if len(normalized.split()) < 20:
        prefix = " ".join(words[:17])
        normalized = f"{prefix}. What happens next?"
    return normalized


def _run(command: list[str]) -> str:
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{command[0]} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout.strip()


def _probe_duration(path: Path) -> float:
    output = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(output)


def _probe_has_audio(path: Path) -> bool:
    output = _run(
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
            str(path),
        ]
    )
    return bool(output.strip())


def _extract_frame(raw_video: Path, frame_path: Path) -> None:
    capture = cv2.VideoCapture(str(raw_video))
    if not capture.isOpened():
        raise RuntimeError("Could not open raw video for frame extraction")
    capture.set(cv2.CAP_PROP_POS_MSEC, 5000)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError("Could not extract a JPEG frame at the 5-second mark")
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Could not encode the 5-second JPEG frame")
    frame_path.write_bytes(encoded.tobytes())


def _generate_script(
    client: OpenAI,
    title: str,
    caption: str,
    date: str,
    unit: str,
    frame_path: Path,
) -> str:
    image_bytes = frame_path.read_bytes()
    image_data = base64.b64encode(image_bytes).decode("ascii")
    last_error = None
    for attempt in range(2):
        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
            {
                "role": "system",
                "content": (
                    "Write one factual documentary cold-open. "
                    "Use only the supplied metadata and single frame. Never invent "
                    "names, locations, charges, injuries, outcomes, or operational details. "
                    "Output exactly 20 to 26 words across exactly two sentences."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Create exactly two sentences totaling 20 to 26 words "
                            "(prefer 22 to 24). "
                            "Sentence 1 states the date and the people or channel involved "
                            "when the metadata supports it. Sentence 2 sets up the initial situation "
                            "without revealing the outcome and ends with a suspense "
                            "question. Metadata:\n"
                            f"Title: {title or 'Not provided'}\n"
                            f"Caption/summary: {caption or 'Not provided'}\n"
                            f"Date: {date or 'Not provided'}\n"
                            f"Channel: {unit or 'Not provided'}"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}",
                            "detail": "low",
                        },
                    },
                ],
            },
            ],
            response_format=ColdOpenScript,
            temperature=0.1,
        )
        package = response.choices[0].message.parsed
        if package is None:
            last_error = "OpenAI did not return the cold-open script"
            continue

        script = " ".join(package.script.strip().split())
        words = script.split()
        word_count = len(words)
        if 20 <= word_count <= 26:
            normalized = _normalize_cold_open(script)
            if 20 <= len(normalized.split()) <= 26:
                return normalized
        last_error = f"Cold-open script had {word_count} words and could not be normalized"
    raise RuntimeError(last_error or "Could not generate a valid cold-open script")


def _synthesize_voice(client: OpenAI, script: str, voice_path: Path) -> None:
    response = client.audio.speech.create(
        model="tts-1",
        voice="onyx",
        speed=1.05,
        input=script,
        response_format="mp3",
    )
    if hasattr(response, "write_to_file"):
        response.write_to_file(str(voice_path))
    elif hasattr(response, "content"):
        voice_path.write_bytes(response.content)
    else:
        response.stream_to_file(str(voice_path))
    if not voice_path.exists() or voice_path.stat().st_size == 0:
        raise RuntimeError("OpenAI TTS did not create intro_voice.mp3")


def _normalize_intro(
    raw_video: Path,
    voice_path: Path,
    duration: float,
    output_path: Path,
) -> None:
    has_audio = _probe_has_audio(raw_video)
    vf = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
        "setsar=1,fps=30,format=yuv420p"
    )

    if has_audio:
        filter_complex = (
            f"[0:v]trim=duration={duration:.3f},setpts=PTS-STARTPTS,{vf}[v];"
            f"[0:a]atrim=duration={duration:.3f},asetpts=PTS-STARTPTS,"
            "volume=0.12,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad,atrim=duration={duration:.3f}[bg];"
            "[1:a]aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume=1.0,apad,atrim=duration={duration:.3f},asetpts=PTS-STARTPTS[voice];"
            "[bg][voice]amix=inputs=2:duration=longest:dropout_transition=0,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=duration={duration:.3f}[a]"
        )
        command = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_video),
            "-i",
            str(voice_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
        ]
    else:
        filter_complex = (
            f"[0:v]trim=duration={duration:.3f},setpts=PTS-STARTPTS,{vf}[v];"
            "[1:a]aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume=1.0,apad,atrim=duration={duration:.3f},asetpts=PTS-STARTPTS[a]"
        )
        command = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_video),
            "-i",
            str(voice_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
        ]

    command.extend(
        [
            "-t",
            f"{duration:.3f}",
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    _run(command)


def _normalize_main(raw_video: Path, output_path: Path) -> None:
    vf = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
        "setsar=1,fps=30,format=yuv420p"
    )
    command = ["ffmpeg", "-y", "-v", "error", "-i", str(raw_video)]
    if _probe_has_audio(raw_video):
        command.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-vf",
                vf,
                "-af",
                "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
            ]
        )
    else:
        command.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                vf,
                "-af",
                "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
                "-shortest",
            ]
        )
    command.extend(
        [
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    _run(command)


def build_intro_video(
    raw_video: Path,
    final_video: Path,
    title: str,
    caption: str,
    date: str,
    unit: str,
    client: OpenAI,
    progress_callback=None,
) -> Path:
    raw_video = Path(raw_video)
    final_video = Path(final_video)
    if not raw_video.exists():
        raise FileNotFoundError(f"Raw video does not exist: {raw_video}")

    final_video.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".intro-",
        dir=str(final_video.parent),
    ) as temp_name:
        temp_dir = Path(temp_name)
        frame_path = temp_dir / "frame_5_seconds.jpg"
        voice_path = temp_dir / "intro_voice.mp3"
        intro_path = temp_dir / "intro_normalized.mp4"
        main_path = temp_dir / "main_normalized.mp4"

        _extract_frame(raw_video, frame_path)
        if progress_callback:
            progress_callback(3, 8, "Generating cold-open script")
        script = _generate_script(
            client,
            title,
            caption,
            date,
            unit,
            frame_path,
        )
        logger.info("Cold-open script: %s", script)
        if progress_callback:
            progress_callback(4, 8, "Synthesizing 7–10 second voiceover")
        _synthesize_voice(client, script, voice_path)

        exact_voice_duration = _probe_duration(voice_path)
        intro_duration = max(7.0, min(exact_voice_duration, 9.0))
        logger.info(
            "Voice duration %.3fs; intro duration %.3fs",
            exact_voice_duration,
            intro_duration,
        )

        if progress_callback:
            progress_callback(5, 8, "Measured voice duration; assembling intro")
        _normalize_intro(raw_video, voice_path, intro_duration, intro_path)
        if progress_callback:
            progress_callback(6, 8, "Normalizing intro and main video")
        _normalize_main(raw_video, main_path)

        assembled_path = temp_dir / "assembled.mp4"
        _run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(intro_path),
                "-i",
                str(main_path),
                "-filter_complex",
                "[0:v:0][0:a:0][1:v:0][1:a:0]"
                "concat=n=2:v=1:a=1[v][a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-r",
                "30",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(assembled_path),
            ]
        )
        os.replace(assembled_path, final_video)

    if not final_video.exists():
        raise RuntimeError("FFmpeg did not produce final video.mp4")
    if not _probe_has_audio(final_video):
        raise RuntimeError("Final assembled video.mp4 has no audio stream")
    return final_video
