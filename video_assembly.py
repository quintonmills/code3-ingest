"""Five-part bodycam assembly for approved drafts."""

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel


class Profanity(BaseModel):
    start: float
    end: float


class NarrativePlan(BaseModel):
    turning_point: float
    profanity: list[Profanity]
    middle_analysis: str
    back_outro: str


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _run(command: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()}")
    return result


def _duration(path: Path) -> float:
    result = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                   "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    value = float(result.stdout.strip())
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid media duration: {path.name}")
    return value


def _video_metadata(path: Path) -> dict:
    result = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=codec_name,width,height,r_frame_rate", "-of", "json", str(path)])
    streams = json.loads(result.stdout)["streams"]
    if not streams:
        raise RuntimeError("Source video has no video track")
    return streams[0]


def _cached_json(path: Path, key: str):
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    return value["data"] if value.get("key") == key else None


def _transcribe(model, source: Path, cache: Path, key: str, report: Callable) -> list[dict]:
    words = _cached_json(cache, key)
    if words is not None:
        report("transcription", "Using cached word-level transcript.")
        return words
    segments, _ = model.transcribe(str(source), beam_size=5, vad_filter=True, word_timestamps=True)
    words = []
    last_report = time.monotonic()
    for segment in segments:
        for word in segment.words or []:
            if word.word.strip():
                words.append({"start": word.start, "end": word.end, "word": word.word.strip()})
        if time.monotonic() - last_report >= 5:
            report("transcription", f"Transcribed through {segment.end:.1f} seconds.")
            last_report = time.monotonic()
    if not words:
        raise RuntimeError("Transcription produced no timestamped words")
    _atomic_json(cache, {"key": key, "data": words})
    return words


def _plan(client, words: list[dict], duration: float, metadata: dict, cache: Path,
          report: Callable) -> NarrativePlan:
    key = _digest({"words": words, "duration": round(duration, 3), "metadata": metadata, "version": 1})
    cached = _cached_json(cache, key)
    if cached is not None:
        report("planning", "Using cached narrative plan.")
        return NarrativePlan.model_validate(cached)
    for attempt in range(3):
        response = client.beta.chat.completions.parse(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": (
                    "Plan a factual bodycam documentary using only the supplied transcript and metadata. "
                    "Metadata may be AI-generated and must not be treated as proof of outcomes or charges. "
                    "Choose the narrative turning point in seconds. Return timestamps for every profanity "
                    "using the exact supplied word start and end times, especially in the first 30 seconds. "
                    "Write a 35-50 word middle analysis of the tactical or legal significance without "
                    "presenting uncertain legal claims as fact, and a 40-60 word outro with a viewer call "
                    "to action. Mention outcomes or charges only if supported; otherwise say they are unknown. "
                    "Do not invent facts. Do not write a hook; the user has supplied one."
                )},
                {"role": "user", "content": json.dumps({"duration": duration, "metadata": metadata, "words": words})},
            ],
            response_format=NarrativePlan,
            temperature=0.1,
        )
        plan = response.choices[0].message.parsed
        if plan is None:
            raise RuntimeError("OpenAI did not return a narrative plan")
        if not math.isfinite(plan.turning_point):
            raise ValueError("Invalid turning point")
        plan.turning_point = min(duration * 0.7, max(duration * 0.3, plan.turning_point))
        if any(not (math.isfinite(p.start) and math.isfinite(p.end) and
                    0 <= p.start < p.end <= duration + 0.1) for p in plan.profanity):
            raise ValueError("Invalid profanity timestamps in narrative plan")
        for profanity in plan.profanity:
            starts = [word["start"] for word in words if abs(word["start"] - profanity.start) <= 0.05]
            ends = [word["end"] for word in words if abs(word["end"] - profanity.end) <= 0.05]
            if not starts or not ends:
                raise ValueError("Profanity timestamps do not match transcript word boundaries")
            profanity.start = min(starts, key=lambda value: abs(value - profanity.start))
            profanity.end = min(ends, key=lambda value: abs(value - profanity.end))
            if profanity.start >= profanity.end:
                raise ValueError("Profanity word boundaries are reversed")
        if 35 <= len(plan.middle_analysis.split()) <= 50 and 40 <= len(plan.back_outro.split()) <= 60:
            _atomic_json(cache, {"key": key, "data": plan.model_dump()})
            return plan
        report("planning", f"Script lengths were outside the requested ranges; retrying ({attempt + 1}/3).")
    raise RuntimeError("OpenAI could not produce scripts within the requested word counts")


def _synthesize(client, name: str, script: str, directory: Path, report: Callable) -> tuple[Path, float]:
    key = _digest({"script": script, "model": "tts-1-hd", "voice": "onyx"})
    audio = directory / f"{name}-{key}.mp3"
    if audio.exists() and audio.stat().st_size:
        report("voiceover", f"Using cached {name} voiceover.")
    else:
        temporary = directory / f".{name}-{key}.tmp"
        try:
            response = client.audio.speech.create(model="tts-1-hd", voice="onyx", input=script,
                                                  response_format="mp3")
            response.write_to_file(str(temporary))
            if not temporary.exists() or not temporary.stat().st_size:
                raise RuntimeError(f"Empty {name} voiceover")
            os.replace(temporary, audio)
        finally:
            temporary.unlink(missing_ok=True)
    return audio, _duration(audio)


def _silences(source: Path, duration: float) -> list[tuple[float, float]]:
    result = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(source),
                   "-af", "silencedetect=noise=-35dB:d=4.0", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?[\d.]+)", result.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*(-?[\d.]+)", result.stderr)]
    if len(starts) > len(ends):
        ends.append(duration)
    return [(max(0, start), min(duration, end)) for start, end in zip(starts, ends) if end > start]


def _kept_ranges(duration: float, silences: list[tuple[float, float]], voice_duration: float,
                 turning_point: float) -> list[tuple[float, float]]:
    # Keep half a second at each edge, and do not trim below eight minutes when possible.
    budget = max(0.0, duration + voice_duration - 480.0)
    removed = []
    for start, end in silences:
        start, end = start + 0.5, end - 0.5
        if end <= start or budget <= 0:
            continue
        end = min(end, start + budget)
        removed.append((start, end))
        budget -= end - start
    kept = []
    cursor = 0.0
    for start, end in removed:
        if start > cursor:
            kept.append((cursor, start))
        cursor = end
    if cursor < duration:
        kept.append((cursor, duration))
    result = []
    for start, end in kept:
        if start < turning_point < end:
            result.extend([(start, turning_point), (turning_point, end)])
        else:
            result.append((start, end))
    return result


def _caption(script: str, path: Path) -> None:
    image = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 50)
    lines = []
    line = ""
    for word in script.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > 1600:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    height = len(lines) * 65
    draw.rounded_rectangle((110, 990 - height, 1810, 1020), radius=15, fill=(0, 0, 0, 185))
    for index, text in enumerate(lines):
        draw.text((960, 1000 - height + index * 65), text, font=font,
                  fill="white", anchor="mt", stroke_width=1, stroke_fill="black")
    image.save(path)


def _render(source: Path, output: Path, voices: list[tuple[Path, float]], scripts: list[str],
            plan: NarrativePlan, ranges: list[tuple[float, float]], duration: float,
            work: Path, report: Callable) -> None:
    captions = [work / f"caption-{name}.png" for name in ("front", "middle", "back")]
    for script, path in zip(scripts, captions):
        _caption(script, path)
    count = len(ranges)
    preview_start = max(0.0, plan.turning_point - 3.0)
    preview_end = plan.turning_point
    final_start = max(0, duration - 1.0)
    source_ranges = ranges + [(preview_start, preview_end),
                              (plan.turning_point, min(duration, plan.turning_point + 1.0)),
                              (final_start, duration)]
    command = ["ffmpeg", "-y", "-hide_banner", "-v", "error"]
    for start, end in source_ranges:
        command.extend(["-ss", f"{start:.4f}", "-t", f"{end - start:.4f}", "-i", str(source)])
    for voice, _ in voices:
        command.extend(["-i", str(voice)])
    for caption in captions:
        command.extend(["-loop", "1", "-framerate", "30", "-i", str(caption)])
    graph = []
    norm = ("scale=1920:1080:force_original_aspect_ratio=increase,"
            "crop=1920:1080,setsar=1,fps=30,format=yuv420p")
    audio_norm = "aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo"
    for i, (start, end) in enumerate(source_ranges[:count + 1]):
        mute = "+".join(
            f"between(t,{max(0, p.start - start - 0.05):.4f},"
            f"{min(end - start, p.end - start + 0.05):.4f})"
            for p in plan.profanity if p.start - 0.05 < end and p.end + 0.05 > start
        ) or "0"
        graph.append(f"[{i}:a]asetpts=PTS-STARTPTS,volume='if({mute},0,1)':eval=frame[muted{i}]")
        graph.append(f"sine=frequency=1000:sample_rate=48000:duration={end - start:.4f},"
                     f"volume='if({mute},0.35,0)':eval=frame[bleep{i}]")
        graph.append(f"[muted{i}][bleep{i}]amix=inputs=2:duration=first:normalize=0,"
                     f"{audio_norm}[a{i}]")
        if i < count:
            graph.append(f"[{i}:v]setpts=PTS-STARTPTS,{norm},"
                         f"scale=1978:1112,crop=1920:1080,setsar=1[vraw{i}]")
            graph.append(f"[a{i}]anull[araw{i}]")
    front, middle, back = [value for _, value in voices]
    zoom = "zoompan=z='min(zoom+0.0002,1.08)':d=1:s=1920x1080:fps=30"
    graph.append(f"[{count}:v]setpts=PTS-STARTPTS,{norm},tpad=stop_mode=clone:stop_duration={front:.4f},"
                 f"trim=duration={front:.4f},{zoom}[frontbase]")
    graph.append(f"[frontbase][{count + 6}:v]overlay=shortest=1[frontv]")
    graph.append(f"[a{count}]volume=0.1,apad,atrim=duration={front:.4f}[previewa]")
    graph.append(f"[{count + 3}:a]{audio_norm},apad,atrim=duration={front:.4f}[frontvoice]")
    graph.append("[previewa][frontvoice]amix=inputs=2:duration=first:normalize=0[fronta]")
    for name, idx, seconds, voice_idx, image_idx, effect in (
        ("middle", count + 1, middle, count + 4, count + 7, f"{zoom},vignette"),
        ("back", count + 2, back, count + 5, count + 8, "gblur=sigma=20"),
    ):
        last_frame = "reverse," if name == "back" else ""
        graph.append(f"[{idx}:v]{last_frame}trim=end_frame=1,"
                     f"setpts=PTS-STARTPTS,{norm},tpad=stop_mode=clone:stop_duration={seconds:.4f},"
                     f"trim=duration={seconds:.4f},{effect}[{name}base]")
        graph.append(f"[{name}base][{image_idx}:v]overlay=shortest=1[{name}v]")
        graph.append(f"[{voice_idx}:a]{audio_norm},apad,atrim=duration={seconds:.4f}[{name}a]")
    before = [i for i, (_, end) in enumerate(ranges) if end <= plan.turning_point + 1e-6]
    after = [i for i, (start, _) in enumerate(ranges) if start >= plan.turning_point - 1e-6]
    inputs = "[frontv][fronta]" + "".join(f"[vraw{i}][araw{i}]" for i in before)
    inputs += "[middlev][middlea]" + "".join(f"[vraw{i}][araw{i}]" for i in after)
    inputs += "[backv][backa]"
    graph.append(f"{inputs}concat=n={count + 3}:v=1:a=1[outv][outa]")
    graph_path = work / "filtergraph.txt"
    graph_path.write_text(";\n".join(graph), encoding="utf-8")
    temporary = work / "rendering.mp4"
    command.extend(["-filter_complex", ";\n".join(graph), "-map", "[outv]", "-map", "[outa]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    "-progress", "pipe:1", "-nostats", str(temporary)])
    total = sum(end - start for start, end in ranges) + front + middle + back
    last_percent = -1
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, text=True)
        assert process.stdout is not None
        try:
            for line in process.stdout:
                if line.startswith("out_time_us="):
                    value = line.split("=", 1)[1].strip()
                    if not value.isdigit():
                        continue
                    percent = min(99, int(int(value) / 1_000_000 / total * 100))
                    if percent >= last_percent + 2:
                        report("render", f"Rendering video: {percent}%.", percent)
                        last_percent = percent
            code = process.wait()
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
        stderr.seek(0)
        error = stderr.read()
    if code:
        raise RuntimeError(f"ffmpeg render failed ({code}): {error.strip()}")
    os.replace(temporary, output)


def log_event(work: Path, job_id: str, stage: str, status: str, progress: int,
              message: str, report: Callable) -> None:
    payload = {"job_id": job_id, "stage": stage, "status": status, "progress_pct": progress,
               "message": message, "timestamp": datetime.now(timezone.utc).isoformat()}
    with (work / "events.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload) + "\n")
    report(stage, f"{stage.title()} ({status}): {message}", progress)


def assemble(source: Path, output: Path, work: Path, model, client, hook: str,
             metadata: dict, source_key: str, report: Callable) -> None:
    work.mkdir(parents=True, exist_ok=True)
    stage = "inspection"

    def event(status: str, message: str, progress: int = 0) -> None:
        log_event(work, metadata["job_id"], stage, status, progress, message, report)

    def update(name: str, message: str, progress: int = 0) -> None:
        if name != stage:
            raise ValueError(f"Unexpected progress stage: {name}")
        event("progress", message, progress)

    try:
        event("started", "Inspecting source video.")
        duration = _duration(source)
        video_metadata = _video_metadata(source)
        audio_stream = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                             "stream=index", "-of", "csv=p=0", str(source)]).stdout.strip()
        if not audio_stream:
            raise RuntimeError("Source video has no audio track")
        if not hook.strip():
            raise ValueError("Approved opening narration is empty")
        event("completed", f"Source duration: {duration:.1f} seconds.", 100)
        stage = "transcription"
        event("started", "Transcribing audio locally.")
        words = _transcribe(model, source, work / "transcript.json", source_key, update)
        event("completed", f"Transcribed {len(words)} words.", 100)
        stage = "planning"
        event("started", "Planning the turning point, profanity, and analysis.")
        plan = _plan(client, words, duration, {**metadata, "video": video_metadata},
                     work / "plan.json", update)
        event("completed", f"Turning point: {plan.turning_point:.1f} seconds; {len(plan.profanity)} profanity intervals.", 100)
        stage = "voiceover"
        event("started", "Generating voiceovers.")
        scripts = [hook.strip(), plan.middle_analysis.strip(), plan.back_outro.strip()]
        voices = []
        for name, script in zip(("front", "middle", "back"), scripts):
            voices.append(_synthesize(client, name, script, work, update))
            event("progress", f"{name.title()} voiceover: {voices[-1][1]:.1f} seconds.", len(voices) * 33)
        event("completed", "Voiceovers ready.", 100)
        stage = "silence"
        event("started", "Detecting extended silence.")
        silences = _silences(source, duration)
        ranges = _kept_ranges(duration, silences, sum(v[1] for v in voices), plan.turning_point)
        retained = sum(end - start for start, end in ranges)
        event("completed", f"Detected {len(silences)} silences; removing {duration - retained:.1f} seconds.", 100)
        stage = "render"
        event("started", "Rendering five segments.")
        _render(source, output, voices, scripts, plan, ranges, duration, work, update)
        event("completed", f"Render complete: {_duration(output):.1f} seconds.", 100)
        for path in [work / "caption-front.png", work / "caption-middle.png",
                     work / "caption-back.png", work / "filtergraph.txt"]:
            path.unlink(missing_ok=True)
    except Exception as exc:
        event("failed", f"{type(exc).__name__}: {exc}")
        raise
