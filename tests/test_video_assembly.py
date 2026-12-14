import json
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import video_assembly as assembly


class VideoAssemblyTests(unittest.TestCase):
    def test_silence_trimming_respects_minimum_and_turning_point(self):
        ranges = assembly._kept_ranges(500, [(20, 40), (200, 230)], 20, 210)
        self.assertAlmostEqual(sum(end - start for start, end in ranges), 460)
        self.assertTrue(all(not (start < 210 < end) for start, end in ranges))
        self.assertEqual(assembly._kept_ranges(100, [(10, 30)], 20, 50), [(0, 50), (50, 100)])

    def test_plan_and_voiceover_are_cached(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = MagicMock()
            plan = assembly.NarrativePlan(
                turning_point=99, profanity=[],
                middle_analysis=" ".join(["middle"] * 35),
                back_outro=" ".join(["outro"] * 40),
            )
            client.beta.chat.completions.parse.return_value.choices = [
                SimpleNamespace(message=SimpleNamespace(parsed=plan))
            ]
            words = [{"start": 0.1, "end": 0.4, "word": "hello"}]
            first = assembly._plan(client, words, 100, {"job_id": "job"}, root / "plan.json", lambda *x: None)
            second = assembly._plan(client, words, 100, {"job_id": "job"}, root / "plan.json", lambda *x: None)
            self.assertEqual((first.turning_point, second.turning_point), (70, 70))
            self.assertEqual(client.beta.chat.completions.parse.call_count, 1)
            response = client.audio.speech.create.return_value
            response.write_to_file.side_effect = lambda path: Path(path).write_bytes(b"audio")
            with patch.object(assembly, "_duration", return_value=2):
                assembly._synthesize(client, "front", "Approved hook", root, lambda *x: None)
                assembly._synthesize(client, "front", "Approved hook", root, lambda *x: None)
                assembly._synthesize(client, "front", "Changed hook", root, lambda *x: None)
            self.assertEqual(client.audio.speech.create.call_count, 2)

    def test_failure_is_recorded_as_structured_event(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(assembly, "_duration", side_effect=RuntimeError("probe failed")):
                with self.assertRaisesRegex(RuntimeError, "probe failed"):
                    assembly.assemble(root / "source.mp4", root / "output.mp4", root, None, None,
                                      "hook", {"job_id": "job"}, "key", lambda *args: None)
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            self.assertEqual([event["status"] for event in events], ["started", "failed"])
            self.assertEqual(events[-1]["job_id"], "job")
            self.assertIn("probe failed", events[-1]["message"])

    def test_failed_render_reuses_transcript_plan_and_all_voiceovers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.mp4"
            voice = root / "voice.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=blue:size=160x90:rate=30:duration=2",
                            "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
                            "-c:v", "libx264", "-c:a", "aac", "-shortest", str(source)],
                           check=True, capture_output=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=500:duration=0.4", str(voice)],
                           check=True, capture_output=True)
            model, client = MagicMock(), MagicMock()
            model.transcribe.return_value = ([SimpleNamespace(
                words=[SimpleNamespace(start=0.3, end=0.6, word="hello")], end=0.6)], None)
            plan = assembly.NarrativePlan(turning_point=1, profanity=[],
                                          middle_analysis=" ".join(["middle"] * 35),
                                          back_outro=" ".join(["outro"] * 40))
            client.beta.chat.completions.parse.return_value.choices = [
                SimpleNamespace(message=SimpleNamespace(parsed=plan))
            ]
            client.audio.speech.create.return_value.write_to_file.side_effect = (
                lambda path: Path(path).write_bytes(voice.read_bytes())
            )
            args = (source, root / "output.mp4", root / "cache", model, client,
                    "Approved hook", {"job_id": "job"}, "source-key", lambda *args: None)
            with patch.object(assembly, "_render", side_effect=RuntimeError("render failed")):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    assembly.assemble(*args)
            assembly.assemble(*args)
            self.assertTrue((root / "output.mp4").exists())
            self.assertEqual(model.transcribe.call_count, 1)
            self.assertEqual(client.beta.chat.completions.parse.call_count, 1)
            self.assertEqual(client.audio.speech.create.call_count, 3)
            events = [json.loads(line) for line in (root / "cache" / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1]["status"], "completed")

    def test_real_filtergraph_renders_with_captions_and_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.mp4"
            voice = root / "voice.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=blue:size=160x90:rate=30:duration=2",
                            "-f", "lavfi", "-i", "sine=frequency=300:duration=2",
                            "-c:v", "libx264", "-c:a", "aac", "-shortest", str(source)],
                           check=True, capture_output=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=500:duration=0.4", str(voice)],
                           check=True, capture_output=True)
            plan = assembly.NarrativePlan(turning_point=1, profanity=[assembly.Profanity(start=0.3, end=0.6)],
                                          middle_analysis="Analysis", back_outro="Outro")
            output = root / "output.mp4"
            updates = []
            assembly._render(source, output, [(voice, 0.4)] * 3, ["Hook", "Analysis", "Outro"],
                             plan, [(0, 1), (1, 2)], 2, root,
                             lambda *args: updates.append(args))
            self.assertTrue(output.exists())
            self.assertAlmostEqual(assembly._duration(output), 3.2, delta=0.3)
            probe = assembly._run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)])
            streams = json.loads(probe.stdout)["streams"]
            video = next(stream for stream in streams if stream["codec_type"] == "video")
            audio = next(stream for stream in streams if stream["codec_type"] == "audio")
            self.assertEqual((video["width"], video["height"], video["pix_fmt"]), (1920, 1080, "yuv420p"))
            self.assertEqual((audio["sample_rate"], audio["channels"]), ("48000", 2))
            self.assertTrue(updates)
            for position, has_caption in [(0.2, True), (0.9, False), (1.6, True),
                                          (2.2, False), (3.0, True)]:
                frame = subprocess.run(
                    ["ffmpeg", "-v", "error", "-ss", str(position), "-i", str(output),
                     "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                    check=True, capture_output=True,
                ).stdout
                pixels = np.array(Image.open(io.BytesIO(frame)).convert("RGB"))[700:1050]
                bright = np.all(pixels > 200, axis=2).sum()
                self.assertEqual(bright > 100, has_caption, f"caption at {position}: {bright}")
            samples = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(output), "-ac", "1", "-ar", "48000",
                 "-f", "f32le", "pipe:1"], check=True, capture_output=True,
            ).stdout
            audio_data = np.frombuffer(samples, dtype="<f4")
            def amplitude(at, frequency):
                samples = audio_data[int(at * 48000):int((at + 0.1) * 48000)]
                return abs(np.dot(samples, np.exp(-2j * np.pi * frequency * np.arange(len(samples)) / 48000)))
            self.assertGreater(amplitude(0.8, 1000), amplitude(0.8, 300) * 3)
            self.assertGreater(amplitude(0.5, 300), amplitude(0.5, 1000) * 3)


if __name__ == "__main__":
    unittest.main()
