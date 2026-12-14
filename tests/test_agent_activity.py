import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import OpenAI

import ingest_worker
import quality_gate
import scout_agent


def streaming_client(output):
    text = json.dumps(output)
    chunks = [text[:len(text) // 2], text[len(text) // 2:]]
    events = []
    for index, chunk in enumerate(chunks):
        delta = {"content": chunk}
        if index == 0:
            delta["role"] = "assistant"
        events.append("data: " + json.dumps({
            "id": "test", "object": "chat.completion.chunk", "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }))
    events.append("data: " + json.dumps({
        "id": "test", "object": "chat.completion.chunk", "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }))
    body = "\n\n".join(events + ["data: [DONE]", ""])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    return OpenAI(api_key="test", http_client=httpx.Client(transport=transport))


class AgentActivityTests(unittest.TestCase):
    def test_streamed_openai_outputs_are_reported_and_parsed(self):
        events = []
        report = lambda key, message, force: events.append((key, message, force))
        with streaming_client({
            "is_genuine_law_enforcement": True, "reason": "yes"
        }) as client:
            self.assertTrue(scout_agent._triage(client, "title", "", "channel", report))
        with streaming_client({
            "title": "Title", "description": "Description", "tags": "",
            "thumbnail_text": "BIG SURPRISE", "chapters": [],
            "narration_script": "Narration", "trim_start_sec": 0, "trim_end_sec": None,
        }) as client:
            result = ingest_worker.generate_package(client, "title", "", "", report)
        self.assertEqual(result.title, "Title")
        with streaming_client({
            "trim_start_sec": 3, "trim_end_sec": 80, "trim_reason": "intro"
        }) as client:
            self.assertEqual(quality_gate.detect_trim_boundaries(client, [], 100, report), (3, 80))
        for key in ("triage", "metadata", "trim"):
            outputs = [message for name, message, _ in events if name == key and "output:" in message]
            self.assertGreaterEqual(len(outputs), 2)
            self.assertIn("{", outputs[-1])

    def test_updates_replace_only_their_own_event_and_preserve_history(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder)
            with patch.object(scout_agent, "CONFIG_DIR", config), \
                 patch.object(scout_agent, "ACTIVITY_PATH", config / "activity_log.json"), \
                 patch.object(scout_agent, "SEEN_PATH", config / "seen.json"), \
                 patch.object(scout_agent, "BLOCKED_PATH", config / "blocked.json"):
                scout_agent.append_activity("old")
                report = scout_agent.activity_reporter("video", "channel")
                report("download", "1 byte", True)
                report("download", "2 bytes", True)
                scout_agent.append_activity("other")
                entries = json.loads((config / "activity_log.json").read_text())
            self.assertEqual([entry["message"] for entry in entries], ["[AIRPORT] old", "[AIRPORT] 2 bytes", "[AIRPORT] other"])
            self.assertEqual(entries[1]["video_id"], "video")

    def test_download_progress_and_stage_events(self):
        events = []
        report = lambda key, message, force: events.append((key, message, force))
        with tempfile.TemporaryDirectory() as folder:
            staging = Path(folder)

            class YoutubeDL:
                def __init__(self, options):
                    self.options = options

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def extract_info(self, url, download):
                    if download:
                        hook = self.options["progress_hooks"][0]
                        hook({"status": "downloading", "downloaded_bytes": 100, "total_bytes": 200})
                        hook({"status": "finished", "downloaded_bytes": 200})
                        (staging / "airport" / "abcdefghijk" / "raw.mp4").touch()
                    return {"id": "abcdefghijk"}

            package = ingest_worker.VideoPackage(
                title="Title", description="Description", tags="", thumbnail_text="BIG SURPRISE",
                narration_script="An encounter unfolds. Watch what happens next."
            )
            with patch.object(ingest_worker, "STAGING_DIR", staging), \
                 patch.object(ingest_worker, "_get_runtime_models", return_value=(None, None)), \
                 patch.object(ingest_worker.yt_dlp, "YoutubeDL", YoutubeDL), \
                 patch.object(ingest_worker, "_extract_preview_screenshots"), \
                 patch.object(ingest_worker, "extract_timestamped_segments", return_value=[]), \
                 patch.object(ingest_worker, "generate_package", return_value=package), \
                 patch.object(ingest_worker, "_probe_duration", return_value=100), \
                 patch.object(quality_gate, "detect_trim_boundaries", return_value=(0, None)):
                ingest_worker._prepare_draft("https://youtu.be/abcdefghijk", report=report)
            messages = [message for key, message, _ in events if key == "download"]
            self.assertTrue(any("100 / 200 bytes" in message for message in messages))
            self.assertTrue(any("200 bytes" in message for message in messages))
            self.assertTrue((staging / "airport" / "abcdefghijk" / "draft_plan.json").exists())


if __name__ == "__main__":
    unittest.main()
