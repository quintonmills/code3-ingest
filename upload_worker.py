import argparse
import fcntl
import json
import logging
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import Page, sync_playwright
from channel_registry import channel_tags, initialize_channels, migrate_legacy_jobs, profile_path


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
PROCESS_LOCK_PATH = BASE_DIR / ".processing.lock"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("upload")


@contextmanager
def exclusive_processing():
    PROCESS_LOCK_PATH.touch(exist_ok=True)
    with PROCESS_LOCK_PATH.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

def get_locator(page: Page, selectors: list[str]):
    for selector in selectors:
        locator = page.locator(selector)
        if locator.count() > 0:
            return locator.first
    return None


def safe_fill(page: Page, selectors: list[str], value: str) -> None:
    locator = get_locator(page, selectors)
    if locator is None:
        deadline_selector = selectors[0]
        for _ in range(60):
            locator = get_locator(page, selectors)
            if locator is not None:
                break
            page.wait_for_timeout(1000)
    if locator is None:
        raise RuntimeError(f"Could not find input: {deadline_selector}")
    locator.wait_for(state="visible", timeout=60000)
    try:
        locator.fill(value)
    except Exception:
        locator.click()
        page.keyboard.press("Control+A")
        page.keyboard.insert_text(value)


def safe_click(page: Page, selectors: list[str], timeout: int = 10000) -> None:
    locator = get_locator(page, selectors)
    if locator is None:
        for _ in range(60):
            locator = get_locator(page, selectors)
            if locator is not None:
                break
            page.wait_for_timeout(1000)
    if locator is None:
        raise RuntimeError(f"Could not find button: {selectors[0]}")
    locator.wait_for(state="visible", timeout=timeout)
    locator.click(timeout=timeout)


def _processing_for_publication(text: str, title: str) -> bool:
    return (
        "needs to finish processing before your video is public on youtube" in text.lower()
        and bool(title.strip())
        and title.strip()[:30].lower() in text.lower()
    )


def wait_for_upload_complete(page: Page, title: str, timeout_ms: int = 900000) -> bool:
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        text = page.locator("body").inner_text(timeout=3000)
        if _processing_for_publication(text, title):
            return False
        if "upload complete" in text.lower():
            return True
        page.wait_for_timeout(5000)
    raise TimeoutError("Timed out waiting for upload completion")


def wait_for_publication(page: Page, title: str, timeout_ms: int = 60000) -> None:
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        text = page.locator("body").inner_text(timeout=3000)
        if re.search(r"video (?:published|shared)", text, re.IGNORECASE) or _processing_for_publication(text, title):
            return
        page.wait_for_timeout(1000)
    raise TimeoutError("YouTube did not confirm publication")


def save_upload_error(folder: Path, exc: Exception, page: Page) -> None:
    (folder / "error.json").write_text(
        json.dumps(
            {
                "error": f"{type(exc).__name__}: {exc}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    try:
        page.screenshot(path=str(folder / "upload_error.png"), full_page=True)
    except Exception:
        logger.exception("Could not save upload error screenshot")


def build_upload_description(meta: dict) -> str:
    title = str(meta.get("title") or "").strip()
    summary = str(meta.get("description") or "").split("\n\n", 1)[0].strip()
    hook = f"{title}. {summary}".strip()
    tag_line = channel_tags(meta.get("channel_id", "airport"))

    if tag_line:
        opening_limit = max(20, 180 - len(tag_line) - 2)
        opening = hook[:opening_limit].rstrip()
        if len(opening) == opening_limit:
            opening = opening.rsplit(" ", 1)[0].rstrip()
        description = f"{opening}\n\n{tag_line}"
    else:
        description = hook
    description = description[:180].rstrip()
    if len(description) < 180:
        description = description + (" " * (180 - len(description)))
    return description


def upload_job(page: Page, folder: Path, meta: dict) -> None:
    video = folder / "video.mp4"
    thumbnail = folder / "thumbnail.jpg"
    if not video.exists() or not thumbnail.exists():
        raise FileNotFoundError("Video or thumbnail is missing")

    page.goto(
        "https://studio.youtube.com",
        wait_until="domcontentloaded",
        timeout=60000,
    )
    page.wait_for_timeout(5000)
    logger.info("YouTube Studio page: %s", page.url)
    if "studio.youtube.com" not in page.url:
        logger.info("Waiting up to five minutes for YouTube sign-in in the browser")
        page.wait_for_url(re.compile(r"^https://studio\.youtube\.com(?:/|$)"), timeout=300000)
    safe_click(
        page,
        [
            "ytcp-button#create-icon",
            "button[aria-label='Create']",
            "button[aria-label='Create videos and more']",
            "button:has-text('Create')",
            "#create-icon",
            "text=Create",
        ],
        timeout=30000,
    )
    safe_click(
        page,
        [
            "tp-yt-paper-item:has-text('Upload videos')",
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
        str(meta["title"])[:100],
    )
    safe_fill(
        page,
        [
            "ytcp-social-suggestion-input #textbox[aria-label='Description']",
            "div[aria-label='Description'][contenteditable=true]",
            "textarea[aria-label='Description']",
            "#description-textarea",
        ],
        build_upload_description(meta),
    )

    thumb_input = get_locator(
        page,
        [
            "input[type=file][accept*='image']",
            "ytcp-thumbnails-entity input[type=file]",
        ],
    )
    if thumb_input is None:
        raise RuntimeError("YouTube Studio thumbnail file input was not found")
    thumb_input.set_input_files(str(thumbnail))

    safe_click(
        page,
        [
            "tp-yt-paper-radio-button[name='NOT_MADE_FOR_KIDS']",
            "tp-yt-paper-radio-button:has-text(\"No, it's not made for kids\")",
            "[name='NOT_MADE_FOR_KIDS']",
            "text=No, it's not made for kids",
        ],
    )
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
        channel_tags(meta.get("channel_id", "airport"))[:450],
    )

    for _ in range(3):
        next_button = get_locator(
            page,
            [
                "button#next-button",
                "#next-button",
                "button:has-text('Next')",
            ],
        )
        if next_button is None:
            raise RuntimeError("YouTube Studio Next button was not found")
        next_button.click(timeout=10000)
        page.wait_for_timeout(1500)

    safe_click(
        page,
        [
            "tp-yt-paper-radio-button[name='PUBLIC']",
            "tp-yt-paper-radio-button:has-text('Public')",
            "text=Public",
        ],
    )
    title = str(meta["title"])
    if not wait_for_upload_complete(page, title):
        return
    safe_click(
        page,
        [
            "#done-button",
            "button:has-text('Publish')",
            "button:has-text('Save')",
        ],
    )
    wait_for_publication(page, title)


def login_mode(channel_id: str = "airport") -> None:
    load_dotenv(BASE_DIR / ".env")
    profile = profile_path(channel_id)
    if channel_id == "airport" and (BASE_DIR / "chrome_profile").is_dir() and not profile.exists():
        raise RuntimeError("Stop the legacy Chrome session before migrating its airport profile")
    profile.mkdir(parents=True, exist_ok=True)
    marker = profile / ".youtube-login-verified"
    marker.unlink(missing_ok=True)
    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(profile),
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto("https://youtube.com", wait_until="domcontentloaded")
        print(f"Sign in to the {channel_id} YouTube account, return to youtube.com, then press Enter.")
        try:
            input()
            page.goto("https://www.youtube.com", wait_until="domcontentloaded")
            page.wait_for_timeout(3000)
            if page.locator("button#avatar-btn, ytd-topbar-menu-button-renderer #avatar-btn").count():
                marker.touch()
                print("YouTube sign-in verified. Ensure the correct channel is selected.")
            else:
                print("YouTube sign-in could not be verified; check the selected account and retry.")
        finally:
            context.close()


def approved_jobs():
    for channel_id in ("airport", "traffic"):
        for folder in sorted((STAGING_DIR / channel_id).glob("*")):
            if folder.is_dir() and not any((folder / name).exists() for name in (
                "error.json", "upload_attempted.flag"
            )) and all((folder / name).is_file() for name in (
                "video.mp4", "meta.json", "approved.flag", "thumbnail.jpg"
            )):
                yield channel_id, folder


def process_approved_job(playwright, channel_id: str, folder: Path) -> None:
    page = None
    context = None
    try:
        with exclusive_processing():
            if not (folder / "approved.flag").is_file() or any(
                (folder / name).exists() for name in ("error.json", "upload_attempted.flag")
            ):
                return
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta.get("channel_id", "airport") != channel_id:
                raise ValueError("Metadata channel does not match staging folder")
            profile = profile_path(channel_id)
            if not profile.is_dir():
                raise RuntimeError(f"No {channel_id} profile; run upload_worker.py --login --channel {channel_id}")
            context = playwright.chromium.launch_persistent_context(
                user_data_dir=str(profile),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
            )
            page = context.pages[0] if context.pages else context.new_page()
            (folder / "upload_attempted.flag").touch()
            upload_job(page, folder, meta)
            context.close()
            context = None
            shutil.rmtree(folder)
            logger.info("Published approved %s video %s", channel_id, folder.name)
    except Exception as exc:
        if folder.is_dir():
            if page:
                save_upload_error(folder, exc, page)
            else:
                (folder / "error.json").write_text(
                    json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2),
                    encoding="utf-8",
                )
        logger.exception("Approved upload failed for %s/%s", channel_id, folder.name)
    finally:
        if context:
            context.close()


def run_approved_upload(channel_id: str, folder: Path) -> None:
    try:
        initialize_channels()
        with sync_playwright() as playwright:
            process_approved_job(playwright, channel_id, folder)
    except Exception as exc:
        if folder.is_dir():
            (folder / "error.json").write_text(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2),
                encoding="utf-8",
            )
        logger.exception("Could not start upload for %s/%s", channel_id, folder.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--login",
        action="store_true",
        help="Open Chrome once for manual YouTube sign-in",
    )
    parser.add_argument("--channel", choices=("airport", "traffic"), default="airport")
    args = parser.parse_args()
    initialize_channels()
    if args.login:
        login_mode(args.channel)
        return

    load_dotenv(BASE_DIR / ".env")
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    migrate_legacy_jobs(STAGING_DIR)

    with sync_playwright() as playwright:
        while True:
            try:
                for channel_id, folder in approved_jobs():
                    process_approved_job(playwright, channel_id, folder)
            except Exception:
                logger.exception("Approved upload failed")
            time.sleep(10)


if __name__ == "__main__":
    main()
