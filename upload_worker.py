import argparse
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from playwright.sync_api import (
    Page,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)

import db


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
PROFILE_DIR = BASE_DIR / "chrome_profile"
LOG_DIR = BASE_DIR / "logs"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("upload")


def next_peak_slot(hour: int, timezone_name: str) -> datetime:
    tz = ZoneInfo(timezone_name)
    now = datetime.now(tz)
    candidate = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    if candidate - now < timedelta(minutes=30):
        candidate += timedelta(days=1)
    return candidate


def get_locator(page: Page, selectors: list[str]):
    for selector in selectors:
        locator = page.locator(selector)
        try:
            if locator.count() > 0:
                return locator.first
        except Exception:
            continue
    return None


def safe_fill(page: Page, selectors: list[str], value: str) -> None:
    locator = get_locator(page, selectors)
    if locator is None:
        raise RuntimeError(f"Could not find input: {selectors[0]}")
    locator.fill(value)


def safe_click(page: Page, selectors: list[str], timeout: int = 10000) -> None:
    locator = get_locator(page, selectors)
    if locator is None:
        raise RuntimeError(f"Could not find button: {selectors[0]}")
    locator.click(timeout=timeout)


def wait_for_upload_complete(page: Page, timeout_ms: int = 900000) -> None:
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        status_text = page.locator("body").inner_text(timeout=3000).lower()
        if "upload complete" in status_text and (
            "sd processing complete" in status_text
            or "sd processing" not in status_text
        ):
            return
        page.wait_for_timeout(5000)
    raise TimeoutError("Timed out waiting for upload and SD processing to complete")


def upload_job(page: Page, job: dict, scheduled_at: datetime) -> str:
    staging = STAGING_DIR / job["dvids_id"]
    video = staging / "video.mp4"
    thumbnail = staging / "thumbnail.jpg"
    if not video.exists() or not thumbnail.exists():
        raise FileNotFoundError("Staging video or thumbnail is missing")

    page.goto("https://studio.youtube.com", wait_until="domcontentloaded")
    safe_click(
        page,
        [
            "button:has-text('Create')",
            "[aria-label='Create']",
            "#create-icon",
        ],
    )
    safe_click(
        page,
        [
            "tp-yt-paper-item:has-text('Upload videos')",
            "ytd-topbar-menu-button-renderer a:has-text('Upload videos')",
            "text=Upload videos",
        ],
    )

    upload_input = get_locator(
        page,
        [
            "input[type=file][accept*='video']",
            "input[type=file]",
        ],
        )
    if upload_input is None:
        raise RuntimeError("YouTube Studio video file input was not found")
    upload_input.set_input_files(str(video))
    page.wait_for_timeout(3000)

    safe_fill(
        page,
        [
            "input#text-input",
            "ytcp-social-suggestion-input #textbox",
            "input[aria-label='Title']",
            "[aria-label='Add a title']",
        ],
        job["title"][:100],
    )
    safe_fill(
        page,
        [
            "ytcp-social-suggestion-input #textbox[aria-label='Description']",
            "div[aria-label='Description'][contenteditable=true]",
            "textarea[aria-label='Description']",
            "#description-textarea",
        ],
        job["description"],
    )

    thumb_input = get_locator(
        page,
        [
            "input[type=file][accept*='image']",
            "ytcp-thumbnails-entity input[type=file]",
        ],
    )
    if thumb_input is not None:
        thumb_input.set_input_files(str(thumbnail))
    else:
        raise RuntimeError("YouTube Studio thumbnail file input was not found")

    kids_selectors = [
        "tp-yt-paper-radio-button[name='NOT_MADE_FOR_KIDS']",
        "tp-yt-paper-radio-button:has-text(\"No, it's not made for kids\")",
        "[name='NOT_MADE_FOR_KIDS']",
        "text=No, it's not made for kids",
    ]
    safe_click(page, kids_selectors)

    safe_click(
        page,
        [
            "button:has-text('Show more')",
            "[aria-label='Show more']",
        ],
        timeout=5000,
    )
    safe_fill(
        page,
        [
            "input#text-input[aria-label='Tags']",
            "ytcp-form-input-container[form-input-id='tags'] input",
            "input[aria-label='Tags']",
        ],
        job["tags"][:450],
    )

    for selector in (
        "button#next-button",
        "#next-button",
        "button:has-text('Next')",
    ):
        locator = page.locator(selector)
        if locator.count() > 0:
            break
    for _ in range(3):
        locator = page.locator("button:has-text('Next')").last
        if locator.count() == 0:
            locator = page.locator("#next-button").last
        locator.click(timeout=10000)
        page.wait_for_timeout(1500)

    safe_click(
        page,
        [
            "tp-yt-paper-radio-button[name='SCHEDULE']",
            "text=Schedule",
            "[aria-label='Schedule']",
        ],
    )

    date_text = scheduled_at.strftime("%Y-%m-%d")
    time_text = scheduled_at.strftime("%H:%M")
    safe_fill(
        page,
        [
            "input[type='date']",
            "ytcp-datetime-picker input[name='datepicker']",
            "[aria-label='Date']",
        ],
        date_text,
    )
    safe_fill(
        page,
        [
            "input[type='time']",
            "ytcp-datetime-picker input[name='timepicker']",
            "[aria-label='Time']",
        ],
        time_text,
    )

    wait_for_upload_complete(page)
    safe_click(
        page,
        [
            "#done-button",
            "button:has-text('Schedule')",
        ],
    )
    page.wait_for_timeout(3000)

    youtube_url = page.url
    link = page.locator("a[href*='/watch?v=']").first
    if link.count() > 0:
        youtube_url = link.get_attribute("href") or youtube_url
        if youtube_url.startswith("/"):
            youtube_url = "https://www.youtube.com" + youtube_url
    return youtube_url


def login_mode() -> None:
    load_dotenv(BASE_DIR / ".env")
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto("https://studio.youtube.com", wait_until="domcontentloaded")
        print("\n>>> A browser window just opened to YouTube Studio.")
        print(">>> Sign into your Google/YouTube account in that window.")
        print(">>> Once you see your YouTube Studio dashboard, come back here and press ENTER.\n")
        try:
            input()
        except EOFError:
            page.wait_for_event("close", timeout=0)
        context.close()



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--login",
        action="store_true",
        help="Open Chrome once for manual YouTube sign-in",
    )
    args = parser.parse_args()
    if args.login:
        login_mode()
        return

    load_dotenv(BASE_DIR / ".env")
    db.init_db()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    hour = int(os.getenv("DAILY_UPLOAD_HOUR", "17"))
    timezone_name = os.getenv("TIMEZONE", "America/New_York")
    if hour < 0 or hour > 23:
        raise ValueError("DAILY_UPLOAD_HOUR must be from 0 through 23")

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            channel="chrome",
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else context.new_page()
        while True:
            try:
                tz = ZoneInfo(timezone_name)
                today = datetime.now(tz).date().isoformat()
                if db.has_daily_scheduled_or_published(today):
                    time.sleep(60)
                    continue

                job = db.claim_pending_upload()
                if not job:
                    time.sleep(60)
                    continue

                scheduled_at = next_peak_slot(hour, timezone_name)
                try:
                    youtube_url = upload_job(page, job, scheduled_at)
                    db.mark_scheduled(
                        job["dvids_id"],
                        scheduled_at.isoformat(),
                        youtube_url,
                    )
                    video = STAGING_DIR / job["dvids_id"] / "video.mp4"
                    if video.exists():
                        video.unlink()
                    logger.info(
                        "Scheduled %s for %s",
                        job["dvids_id"],
                        scheduled_at.isoformat(),
                    )
                except Exception as exc:
                    logger.exception("Upload failed for %s", job["dvids_id"])
                    staging = STAGING_DIR / job["dvids_id"]
                    staging.mkdir(parents=True, exist_ok=True)
                    try:
                        page.screenshot(
                            path=str(staging / f"error_{job['dvids_id']}.png"),
                            full_page=True,
                        )
                    except Exception:
                        logger.exception("Could not save upload error screenshot")
                    db.mark_failed(
                        job["dvids_id"],
                        f"{type(exc).__name__}: {exc}",
                    )
            except Exception:
                logger.exception("Unexpected upload worker error")
            time.sleep(30)


if __name__ == "__main__":
    main()
