import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

import channel_registry
import dashboard
import ingest_worker
import scout_agent
import upload_worker


class ChannelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patches = [
            patch.object(channel_registry, "BASE_DIR", self.root),
            patch.object(channel_registry, "CONFIG_PATH", self.root / "agent_config" / "channels.json"),
            patch.object(dashboard, "STAGING_DIR", self.root / "staging"),
            patch.object(dashboard, "CONFIG_DIR", self.root / "agent_config"),
            patch.object(ingest_worker, "STAGING_DIR", self.root / "staging"),
            patch.object(upload_worker, "STAGING_DIR", self.root / "staging"),
            patch.object(upload_worker, "PROCESS_LOCK_PATH", self.root / ".processing.lock"),
            patch.object(scout_agent, "CONFIG_DIR", self.root / "agent_config"),
            patch.object(scout_agent, "SEEN_PATH", self.root / "agent_config" / "seen_video_ids.json"),
            patch.object(scout_agent, "BLOCKED_PATH", self.root / "agent_config" / "blocked_channels.json"),
            patch.object(scout_agent, "ACTIVITY_PATH", self.root / "agent_config" / "activity_log.json"),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_initialization_and_legacy_migration(self):
        old = self.root / "chrome_profile"
        old.mkdir()
        (old / "session").write_text("login")
        (old / "SingletonLock").symlink_to("host-123")
        with patch.object(channel_registry, "_legacy_profile_in_use", return_value=True):
            channels = channel_registry.initialize_channels()
        self.assertEqual(channels, channel_registry.DEFAULT_CHANNELS)
        self.assertFalse((self.root / "profiles" / "airport").exists())
        with patch.object(channel_registry, "_legacy_profile_in_use", return_value=False):
            channel_registry.initialize_channels()
        self.assertEqual((self.root / "profiles" / "airport" / "session").read_text(), "login")
        self.assertFalse((self.root / "profiles" / "airport" / "SingletonLock").exists())
        (old / "session").write_text("changed")
        channel_registry.initialize_channels()
        self.assertEqual((self.root / "profiles" / "airport" / "session").read_text(), "login")

    def test_channels_cannot_share_a_browser_profile(self):
        channels = channel_registry.initialize_channels()
        channels["traffic"]["profile_dir"] = channels["airport"]["profile_dir"]
        channel_registry.CONFIG_PATH.write_text(json.dumps(channels))
        with self.assertRaisesRegex(ValueError, "different browser profiles"):
            channel_registry.load_channels()

    def test_legacy_job_migration_and_namespaced_routes(self):
        staging = self.root / "staging"
        old = staging / "abcdefghijk"
        old.mkdir(parents=True)
        (old / "draft_plan.json").write_text(json.dumps({"title": "Airport draft"}))
        traffic = staging / "traffic" / "abcdefghijk"
        traffic.mkdir(parents=True)
        (traffic / "draft_plan.json").write_text(json.dumps({"title": "Traffic draft", "channel_id": "traffic"}))
        with patch.object(dashboard, "run_ingest_safely") as ingest:
            with TestClient(dashboard.app) as client:
                status = client.get("/api/status").json()
                self.assertEqual({job["channel_id"] for job in status["awaiting_approval"]}, {"airport", "traffic"})
                html = client.get("/").text
                self.assertIn('data-channel="traffic"', html)
                self.assertIn("/staging/traffic/abcdefghijk/preview_1.jpg", html)
                self.assertEqual(client.post("/api/jobs/traffic/abcdefghijk/reject").status_code, 200)
                self.assertTrue((staging / "airport" / "abcdefghijk").exists())
                response = client.post("/api/ingest", json={"url": "https://youtu.be/ZYXWVUTSRQP", "channel_id": "traffic"})
                self.assertEqual(response.status_code, 200)
                ingest.assert_called_once_with("https://youtu.be/ZYXWVUTSRQP", "traffic")
                self.assertEqual(client.post("/api/ingest", json={"url": "https://youtu.be/abcdefghijk", "channel_id": "airport"}).status_code, 409)
                processing = staging / "traffic" / "processing1"
                processing.mkdir()
                (processing / "progress.json").write_text("{}")
                self.assertEqual(client.post("/api/ingest", json={"url": "https://youtu.be/processing1", "channel_id": "traffic"}).status_code, 409)
                self.assertTrue((processing / "progress.json").exists())
                self.assertEqual(client.post("/api/jobs/unknown/abcdefghijk/reject").status_code, 404)

    def test_preview_urls_serve_the_correct_channel_images(self):
        staging = self.root / "staging"
        for channel in ("airport", "traffic"):
            folder = staging / channel / "abcdefghijk"
            folder.mkdir(parents=True)
            (folder / "draft_plan.json").write_text(json.dumps({"channel_id": channel, "title": channel}))
            (folder / "preview_1.jpg").write_bytes(channel.encode())
        with TestClient(dashboard.app) as client:
            page = client.get("/")
            for channel in ("airport", "traffic"):
                path = f"/staging/{channel}/abcdefghijk/preview_1.jpg"
                self.assertIn(path, page.text)
                response = client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, channel.encode())
            self.assertEqual(client.get("/staging/unknown/abcdefghijk/preview_1.jpg").status_code, 404)

    def test_scout_one_per_channel_and_filtered_queries(self):
        channel_registry.initialize_channels()
        scout_agent.initialize_config()
        scout_agent.SEEN_PATH.write_text(json.dumps(["seen0000000"]))
        scout_agent.BLOCKED_PATH.write_text(json.dumps(["blocked"]))
        searches = []
        class FakeYoutubeDL:
            def __init__(self, options):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def extract_info(self, url, download):
                searches.append(url)
                query = parse_qs(urlparse(url).query)["search_query"][0]
                chosen = "air00000000" if query == "body cam airport" else "traf0000000"
                return {"entries": [
                    {"id": "seen0000000", "view_count": 100},
                    {"id": "block000000", "channel": "blocked", "view_count": 90},
                    {"id": chosen, "channel": "source", "view_count": 80, "duration": 779},
                    {"id": "extra000000", "view_count": 70, "duration": 500},
                ]}
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test"}), \
             patch.object(scout_agent, "OpenAI"), \
             patch.object(scout_agent.yt_dlp, "YoutubeDL", FakeYoutubeDL), \
             patch.object(scout_agent, "_triage", return_value=True) as triage, \
             patch.object(scout_agent, "prepare_draft") as prepare:
            result = scout_agent.run_scout_once()
        self.assertEqual(result["staged"], 2)
        self.assertEqual([call.kwargs["channel_id"] for call in prepare.call_args_list], ["airport", "traffic"])
        self.assertEqual([call.args[-1] for call in triage.call_args_list], ["airport", "traffic"])
        self.assertEqual([parse_qs(urlparse(url).query) for url in searches], [
            {"search_query": ["body cam airport"], "sp": ["CAMSAggC"]},
            {"search_query": ["bodycam traffic"], "sp": ["CAMSAggC"]},
        ])
        for event in json.loads(scout_agent.ACTIVITY_PATH.read_text()):
            self.assertTrue(event["message"].startswith(f"[{event['channel_id'].upper()}]"))

    def test_scout_enforces_duration_and_checks_missing_metadata(self):
        channel_registry.initialize_channels()
        scout_agent.initialize_config()
        lookups = []

        class FakeYoutubeDL:
            def __init__(self, options):
                self.options = options
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def extract_info(self, url, download):
                query = parse_qs(urlparse(url).query)
                if self.options.get("extract_flat"):
                    if query["search_query"][0] == "body cam airport":
                        return {"entries": [
                            {"id": "long0000000", "duration": 780, "view_count": 100},
                            {"id": "fraction000", "duration": 779.1, "view_count": 99},
                            {"id": "live0000000", "duration": 120, "is_live": True, "view_count": 98},
                            {"id": "failed00000", "view_count": 97},
                            {"id": "missing0000", "view_count": 96},
                            {"id": "probelong00", "view_count": 95},
                            {"id": "exact000000", "duration": 779, "view_count": 94},
                        ]}
                    return {"entries": [{"id": "probeshort0", "view_count": 100}]}
                video_id = query["v"][0]
                lookups.append(video_id)
                if video_id == "failed00000":
                    raise RuntimeError("metadata unavailable")
                return {"duration": {
                    "missing0000": None, "probelong00": 780, "probeshort0": 779,
                }[video_id]}

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test"}), \
             patch.object(scout_agent, "OpenAI"), \
             patch.object(scout_agent.yt_dlp, "YoutubeDL", FakeYoutubeDL), \
             patch.object(scout_agent, "_triage", return_value=True) as triage, \
             patch.object(scout_agent, "prepare_draft") as prepare:
            result = scout_agent.run_scout_once()

        self.assertEqual(result["staged"], 2)
        self.assertEqual([call.args[0].split("=")[-1] for call in prepare.call_args_list], [
            "exact000000", "probeshort0",
        ])
        self.assertEqual(triage.call_count, 2)
        self.assertEqual(lookups, ["failed00000", "missing0000", "probelong00", "probeshort0"])
        activity = json.loads(scout_agent.ACTIVITY_PATH.read_text())
        self.assertTrue(any("duration lookup failed" in item["message"] for item in activity))
        self.assertTrue(any("duration is unavailable or invalid" in item["message"] for item in activity))
        self.assertTrue(any("exceeds the 12:59 limit" in item["message"] for item in activity))

    def test_persona_applies_to_metadata_and_narration(self):
        channel_registry.initialize_channels()
        package = ingest_worker.VideoPackage(
            title="Title", description="Description", tags="", thumbnail_text="BIG SURPRISE",
            narration_script="The stop began. Watch what happens next."
        )
        stream = MagicMock()
        stream.__iter__.return_value = iter([])
        stream.get_final_completion.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=package))]
        )
        client = MagicMock()
        client.beta.chat.completions.stream.return_value.__enter__.return_value = stream
        ingest_worker.generate_package(client, "title", "", "", channel_id="traffic")
        prompt = client.beta.chat.completions.stream.call_args.kwargs["messages"][0]["content"]
        self.assertIn(channel_registry.DEFAULT_CHANNELS["traffic"]["persona_hint"], prompt)
        self.assertIn("trafficstop", package.tags)

    def test_traffic_draft_and_render_persist_channel(self):
        channel_registry.initialize_channels()
        class FakeYoutubeDL:
            def __init__(self, options):
                self.options = options
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def extract_info(self, url, download):
                if download:
                    (self_path / "raw.mp4").touch()
                return {"id": "abcdefghijk"}

        self_path = self.root / "staging" / "traffic" / "abcdefghijk"
        package = ingest_worker.VideoPackage(
            title="Title", description="Description", tags="", thumbnail_text="BIG SURPRISE",
            narration_script="A traffic stop unfolds. Watch what happens next."
        )
        with patch.object(ingest_worker, "_get_runtime_models", return_value=(None, None)), \
             patch.object(ingest_worker.yt_dlp, "YoutubeDL", FakeYoutubeDL), \
             patch.object(ingest_worker, "_extract_preview_screenshots"), \
             patch.object(ingest_worker, "extract_timestamped_segments", return_value=[]), \
             patch.object(ingest_worker, "generate_package", return_value=package) as generate, \
             patch.object(ingest_worker, "_probe_duration", return_value=100), \
             patch.object(ingest_worker.quality_gate, "detect_trim_boundaries", return_value=(0, None)), \
             patch.object(ingest_worker.quality_gate, "plan_visual_edit", return_value=SimpleNamespace(action="none")), \
             patch.object(ingest_worker, "_render_visual_edit"), \
             patch.object(ingest_worker.video_assembly, "assemble") as assembly, \
             patch.object(ingest_worker, "build_thumbnail"):
            ingest_worker._prepare_draft("https://youtu.be/abcdefghijk", "traffic")
            draft = json.loads((self_path / "draft_plan.json").read_text())
            self.assertEqual(draft["channel_id"], "traffic")
            self.assertEqual(generate.call_args.args[-1], "traffic")
            ingest_worker._render_approved_draft("traffic", "abcdefghijk", "Title", "Description", "Narration", "")
            meta = json.loads((self_path / "meta.json").read_text())
            self.assertEqual(meta["channel_id"], "traffic")
            self.assertIn("trafficstop", meta["tags"])
            self.assertEqual(assembly.call_args.kwargs["hook"], "Narration")

    def test_failed_render_can_be_retried_with_approved_edits(self):
        folder = self.root / "staging" / "airport" / "abcdefghijk"
        folder.mkdir(parents=True)
        (folder / "raw.mp4").touch()
        (folder / "draft_plan.json").write_text(json.dumps({"title": "Original", "channel_id": "airport"}))
        (folder / "error.json").write_text(json.dumps({"error": "render failed"}))
        with patch.object(dashboard, "render_approved_draft") as render:
            with TestClient(dashboard.app) as client:
                retry = client.get("/api/agent-status").json()["awaiting_approval"]
                self.assertEqual(retry[0]["error"], "render failed")
                response = client.post("/api/jobs/airport/abcdefghijk/render", json={
                    "title": "Edited", "description": "Description", "narration_script": "Exact hook",
                    "edit_instruction": "Crop bottom",
                })
                self.assertEqual(response.status_code, 200)
                render.assert_called_once_with("airport", "abcdefghijk", "Edited", "Description",
                                               "Exact hook", "Crop bottom")
        draft = json.loads((folder / "draft_plan.json").read_text())
        self.assertEqual(draft["narration_script"], "Exact hook")
        self.assertEqual(draft["edit_instruction"], "Crop bottom")

    def test_failed_or_interrupted_upload_is_not_retried_automatically(self):
        channel_registry.initialize_channels()
        folder = self.root / "staging" / "traffic" / "abcdefghijk"
        folder.mkdir(parents=True)
        for name in ("video.mp4", "thumbnail.jpg", "approved.flag", "meta.json"):
            (folder / name).touch()
        self.assertEqual(list(upload_worker.approved_jobs()), [("traffic", folder)])
        (folder / "upload_attempted.flag").touch()
        self.assertEqual(list(upload_worker.approved_jobs()), [])
        (folder / "upload_attempted.flag").unlink()
        (folder / "error.json").touch()
        self.assertEqual(list(upload_worker.approved_jobs()), [])

    def test_approval_starts_upload_without_a_running_worker(self):
        folder = self.root / "staging" / "airport" / "abcdefghijk"
        folder.mkdir(parents=True)
        for name in ("video.mp4", "thumbnail.jpg", "meta.json"):
            (folder / name).touch()
        with patch.object(upload_worker, "run_approved_upload") as upload:
            with TestClient(dashboard.app) as client:
                self.assertEqual(client.post("/api/jobs/airport/abcdefghijk/approve").status_code, 200)
                upload.assert_called_once_with("airport", folder)
                self.assertEqual(client.post("/api/jobs/airport/abcdefghijk/approve").status_code, 409)

    def test_worker_does_not_repeat_an_attempt_after_waiting_for_lock(self):
        channel_registry.initialize_channels()
        folder = self.root / "staging" / "airport" / "abcdefghijk"
        folder.mkdir(parents=True)
        (folder / "approved.flag").touch()
        (folder / "upload_attempted.flag").touch()
        playwright = MagicMock()
        upload_worker.process_approved_job(playwright, "airport", folder)
        playwright.chromium.launch_persistent_context.assert_not_called()
        self.assertTrue(folder.exists())

    def test_unconfirmed_publication_keeps_the_job(self):
        channel_registry.initialize_channels()
        (self.root / "profiles" / "airport").mkdir(parents=True)
        folder = self.root / "staging" / "airport" / "abcdefghijk"
        folder.mkdir(parents=True)
        (folder / "approved.flag").touch()
        (folder / "meta.json").write_text(json.dumps({"channel_id": "airport"}))
        with patch.object(upload_worker, "upload_job", side_effect=TimeoutError("Publication not confirmed")):
            upload_worker.process_approved_job(MagicMock(), "airport", folder)
        self.assertTrue((folder / "upload_attempted.flag").exists())
        self.assertIn("Publication not confirmed", (folder / "error.json").read_text())

    def test_processing_confirmation_is_matched_to_the_video(self):
        title = "Shoplifter's Shocking Confession Turns Legal Battle"
        notice = (
            "The standard definition (SD) version of your video needs to finish "
            "processing before your video is public on YouTube\n" + title
        )
        page = MagicMock()
        page.locator.return_value.inner_text.return_value = notice
        self.assertFalse(upload_worker.wait_for_upload_complete(page, title))
        upload_worker.wait_for_publication(page, title)
        self.assertFalse(upload_worker._processing_for_publication(notice, "Another video"))

    def test_upload_can_be_published_before_sd_processing_finishes(self):
        page = MagicMock()
        page.locator.return_value.inner_text.return_value = "Upload complete. SD processing"
        self.assertTrue(upload_worker.wait_for_upload_complete(page, "Title"))

    def test_upload_uses_profile_matching_folder_and_rejects_mismatch(self):
        channel_registry.initialize_channels()
        for channel in ("airport", "traffic"):
            (self.root / "profiles" / channel).mkdir(parents=True)
        folder = self.root / "staging" / "traffic" / "abcdefghijk"
        folder.mkdir(parents=True)
        for name in ("video.mp4", "thumbnail.jpg", "approved.flag"):
            (folder / name).touch()
        (folder / "meta.json").write_text(json.dumps({"channel_id": "airport", "title": "test"}))
        playwright = MagicMock()
        with patch.object(upload_worker, "upload_job") as upload:
            upload_worker.process_approved_job(playwright, "traffic", folder)
            upload.assert_not_called()
            playwright.chromium.launch_persistent_context.assert_not_called()
            self.assertTrue((folder / "error.json").exists())
            (folder / "error.json").unlink()
            (folder / "meta.json").write_text(json.dumps({"channel_id": "traffic", "title": "test"}))
            upload_worker.process_approved_job(playwright, "traffic", folder)
            upload.assert_called_once()
            self.assertEqual(playwright.chromium.launch_persistent_context.call_args.kwargs["user_data_dir"], str(self.root / "profiles" / "traffic"))
            self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
