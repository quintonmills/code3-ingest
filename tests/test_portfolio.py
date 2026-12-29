import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import channel_registry
import dashboard
import ingest_worker
import portfolio
import scout_agent


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.root = root
        patches = [
            patch.dict(os.environ, {"PORTFOLIO_MODE": "1", "PORTFOLIO_QUOTA_DB": str(root / "quota.db")}),
            patch.object(channel_registry, "BASE_DIR", root),
            patch.object(channel_registry, "CONFIG_PATH", root / "agent_config" / "channels.json"),
            patch.object(dashboard, "STAGING_DIR", root / "staging"),
            patch.object(dashboard, "CONFIG_DIR", root / "agent_config"),
            patch.object(ingest_worker, "STAGING_DIR", root / "staging"),
            patch.object(scout_agent, "CONFIG_DIR", root / "agent_config"),
            patch.object(scout_agent, "SEEN_PATH", root / "agent_config" / "seen_video_ids.json"),
            patch.object(scout_agent, "BLOCKED_PATH", root / "agent_config" / "blocked_channels.json"),
            patch.object(scout_agent, "ACTIVITY_PATH", root / "agent_config" / "activity_log.json"),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        portfolio._requests.clear()

    def test_public_quotas_survive_restart_and_upload_is_disabled(self):
        ready = self.root / "staging" / "airport" / "abcdefghijk"
        ready.mkdir(parents=True)
        for name in ("video.mp4", "thumbnail.jpg"):
            (ready / name).touch()
        (ready / "meta.json").write_text("{}")
        with patch.object(dashboard, "run_ingest_safely") as ingest:
            for attempt in range(4):
                with TestClient(dashboard.app) as client:
                    response = client.post("/api/ingest", json={
                        "url": f"https://youtu.be/abcdefghi{attempt:02d}", "channel_id": "airport",
                    })
                    self.assertEqual(response.status_code, 200 if attempt < 3 else 429)
                    self.assertEqual(client.post("/api/jobs/airport/abcdefghijk/approve").status_code, 403)
                    page = client.get("/").text
                    self.assertIn("YouTube publishing disabled", page)
                    self.assertNotIn(">Approve for Upload</button>", page)
            self.assertEqual(ingest.call_count, 3)
            self.assertEqual(ingest.call_args_list[0].args[0], "https://www.youtube.com/watch?v=abcdefghi00")

    def test_invalid_urls_do_not_consume_quota(self):
        with TestClient(dashboard.app) as client:
            for url in (
                "https://evil.example/?v=abcdefghijk",
                "https://youtube.com.evil.example/watch?v=abcdefghijk",
                "https://youtube.com@evil.example/watch?v=abcdefghijk",
                "https://youtube.com:444/watch?v=abcdefghijk",
                "https://youtube.com/watch?v=abcdefghijk&v=12345678901",
            ):
                self.assertEqual(client.post("/api/ingest", json={"url": url}).status_code, 400)
            with patch.object(dashboard, "run_ingest_safely"):
                self.assertEqual(client.post("/api/ingest", json={"url": "https://youtu.be/abcdefghijk"}).status_code, 200)

    def test_busy_service_rejects_work_and_deletion(self):
        folder = self.root / "staging" / "airport" / "abcdefghijk"
        folder.mkdir(parents=True)
        with TestClient(dashboard.app) as client:
            self.assertTrue(portfolio.acquire_work())
            try:
                self.assertEqual(client.post("/api/agents/scout-now").status_code, 429)
                self.assertEqual(client.post("/api/jobs/airport/abcdefghijk/delete").status_code, 409)
            finally:
                portfolio.release_work()
            self.assertTrue(folder.exists())

    def test_render_has_separate_daily_limit(self):
        folder = self.root / "staging" / "airport" / "abcdefghijk"
        folder.mkdir(parents=True)
        (folder / "draft_plan.json").write_text("{}")
        payload = {"title": "Title", "description": "Description", "narration_script": "Narration"}
        with patch.object(dashboard, "render_approved_draft"), TestClient(dashboard.app) as client:
            for attempt in range(4):
                response = client.post("/api/jobs/airport/abcdefghijk/render", json=payload)
                self.assertEqual(response.status_code, 200 if attempt < 3 else 429)

    def test_expired_jobs_are_removed_when_new_work_starts(self):
        old = self.root / "staging" / "airport" / "abcdefghijk"
        recent = self.root / "staging" / "traffic" / "abcdefghijk"
        old.mkdir(parents=True)
        recent.mkdir(parents=True)
        expired = time.time() - 25 * 60 * 60
        os.utime(old, (expired, expired))
        with patch.object(dashboard, "run_ingest_safely"), TestClient(dashboard.app) as client:
            response = client.post("/api/ingest", json={"url": "https://youtu.be/12345678901"})
            self.assertEqual(response.status_code, 200)
        self.assertFalse(old.exists())
        self.assertTrue(recent.exists())

    def test_missing_quota_disk_fails_closed(self):
        with patch.dict(os.environ, {"PORTFOLIO_QUOTA_DB": str(self.root / "missing" / "quota.db")}):
            with self.assertRaisesRegex(RuntimeError, "quota disk"):
                with TestClient(dashboard.app):
                    pass

    def test_rejects_long_source_before_loading_models(self):
        class YoutubeDL:
            def __init__(self, options):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def extract_info(self, url, download):
                return {"id": "abcdefghijk", "duration": 1201}

        with patch.object(ingest_worker.yt_dlp, "YoutubeDL", YoutubeDL), \
             patch.object(ingest_worker, "_get_runtime_models") as models:
            with self.assertRaisesRegex(ValueError, "20 minutes"):
                ingest_worker._prepare_draft("https://youtu.be/abcdefghijk")
            models.assert_not_called()

    def test_download_size_limit_removes_partial_source(self):
        root = self.root

        class YoutubeDL:
            def __init__(self, options):
                self.options = options
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def extract_info(self, url, download):
                if download:
                    (root / "staging" / "airport" / "abcdefghijk" / "raw.mp4.part").touch()
                    self.options["progress_hooks"][0]({
                        "status": "downloading", "filename": "raw.mp4",
                        "downloaded_bytes": portfolio.MAX_SOURCE_BYTES + 1,
                    })
                return {"id": "abcdefghijk", "duration": 1200}

        with patch.object(ingest_worker.yt_dlp, "YoutubeDL", YoutubeDL), \
             patch.object(ingest_worker, "_get_runtime_models", return_value=(None, None)):
            with self.assertRaisesRegex(ValueError, "500 MiB"):
                ingest_worker._prepare_draft("https://youtu.be/abcdefghijk")
        self.assertFalse((root / "staging" / "airport" / "abcdefghijk" / "raw.mp4.part").exists())


if __name__ == "__main__":
    unittest.main()
