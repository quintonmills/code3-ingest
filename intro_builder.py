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
    script = script.rstrip(".!?")
    sentences = re.split(r"(?<=[.!?])\s+", script)
    if len(sentences) >= 2:
        first = sentences[0].rstrip(".!?")
        second = " ".join(sentences[1:]).rstrip(".!?")
    else:
        midpoint = max(1, len(words) // 2)
        first = " ".join(words[:midpoint])
        second = " ".join(words[midpoint:])
    normalized = f"{first}. {second} What was inside?"
    normalized_words = normalized.split()
    if len(normalized_words) > 24:
        normalized_words = normalized_words[:21] + ["What", "was", "inside?"]
    normalized = " ".join(normalized_words)
    if len(normalized.split()) < 18:
        normalized = f"{normalized} Watch what happens next."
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
    persona_hint: str = "",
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
                    "Open immediately with the inciting action or stakes. Output exactly "
                    "18 to 24 words across exactly two sentences; end with a crisp "
                    "3-to-4 word micro-cliffhanger. "
                    f"Target channel niche: {persona_hint}"
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Create exactly two sentences totaling 18 to 24 words "
                            "(prefer 20 to 22). Skip date-first introductions. "
                            "Sentence 1 opens on the inciting action or immediate stakes. "
                            "Sentence 2 sets up the situation without spoilers and ends "
                            "with a 3-to-4 word micro-cliffhanger such as "
                            "\"What was inside?\" or \"Watch what happens next.\" Metadata:\n"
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
        if 18 <= word_count <= 24:
            normalized = _normalize_cold_open(script)
            if 18 <= len(normalized.split()) <= 24:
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
    voice_duration: float | None = None,
) -> None:
    has_audio = _probe_has_audio(raw_video)
    vf = (
        "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
        "setsar=1,fps=30,format=yuv420p"
    )

    if has_audio:
        narration_end = max(
            0.1,
            min(
                duration,
                float(voice_duration if voice_duration is not None else duration),
            ),
        )
        filter_complex = (
            f"[0:v]trim=duration={duration:.3f},setpts=PTS-STARTPTS,{vf}[v];"
            f"[0:a]atrim=duration={duration:.3f},asetpts=PTS-STARTPTS,"
            f"volume='if(lt(t,{narration_end:.3f}),0.0,1.0)':"
            "eval=frame,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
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
    client: OpenAI,
    title: str | None = None,
    caption: str | None = None,
    date: str | None = None,
    unit: str | None = None,
    progress_callback=None,
    narration_script: str | None = None,
    persona_hint: str = "",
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

        if narration_script and narration_script.strip():
            script = " ".join(narration_script.strip().split())
        else:
            _extract_frame(raw_video, frame_path)
            if progress_callback:
                progress_callback(3, 8, "Generating cold-open script")
            script = _generate_script(
                client,
                title or "",
                caption or "",
                date or "",
                unit or "",
                frame_path,
                persona_hint,
            )
        logger.info("Cold-open script: %s", script)
        if progress_callback:
            progress_callback(4, 8, "Synthesizing 7–10 second voiceover")
        _synthesize_voice(client, script, voice_path)

        exact_voice_duration = _probe_duration(voice_path)
        intro_duration = max(
            7.0,
            min(exact_voice_duration + 0.55, 9.0),
        )
        logger.info(
            "Voice duration %.3fs; intro duration %.3fs",
            exact_voice_duration,
            intro_duration,
        )

        if progress_callback:
            progress_callback(5, 8, "Measured voice duration; assembling intro")
        _normalize_intro(
            raw_video,
            voice_path,
            intro_duration,
            intro_path,
            voice_duration=exact_voice_duration,
        )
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
