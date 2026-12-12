import argparse
import fcntl
import json
import logging
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import Page, sync_playwright


BASE_DIR = Path(__file__).resolve().parent
STAGING_DIR = BASE_DIR / "staging"
PROFILE_DIR = BASE_DIR / "chrome_profile"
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

FIXED_TAGS = (
    "#bodycam#bodycamfootage#policebodycam"
    "#arrest#airportbodycam#airport"
)
FIXED_TAG_LINE = (
    "#bodycam#bodycamfootage#policebodycam"
    "#arrest#airportbodycam#airport"
)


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


def wait_for_upload_complete(page: Page, timeout_ms: int = 900000) -> None:
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        text = page.locator("body").inner_text(timeout=3000).lower()
        if "upload complete" in text:
            if "sd processing" not in text or "sd processing complete" in text:
                return
        page.wait_for_timeout(5000)
    raise TimeoutError("Timed out waiting for upload and SD processing")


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
    tag_line = FIXED_TAG_LINE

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
        raise RuntimeError(
            f"YouTube Studio did not open correctly; browser URL is {page.url}"
        )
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
        FIXED_TAGS[:450],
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
    wait_for_upload_complete(page)
    safe_click(
        page,
        [
            "#done-button",
            "button:has-text('Publish')",
            "button:has-text('Save')",
        ],
    )
    page.wait_for_timeout(3000)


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
        page.goto("https://youtube.com", wait_until="domcontentloaded")
        print("Sign in to YouTube, then keep this window open.")
        try:
            input()
        except EOFError:
            context.close()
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
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else context.new_page()
        while True:
            try:
                for folder in sorted(STAGING_DIR.iterdir()):
                    if not folder.is_dir():
                        continue
                    video = folder / "video.mp4"
                    meta_path = folder / "meta.json"
                    approved = folder / "approved.flag"
                    thumbnail = folder / "thumbnail.jpg"
                    if not (
                        video.exists()
                        and meta_path.exists()
                        and approved.exists()
                        and thumbnail.exists()
                    ):
                        continue
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        with exclusive_processing():
                            upload_job(page, folder, meta)
                            shutil.rmtree(folder)
                            logger.info("Published approved video %s", folder.name)
                    except Exception as exc:
                        save_upload_error(folder, exc, page)
                        logger.exception("Approved upload failed for %s", folder.name)
            except Exception:
                logger.exception("Approved upload failed")
            time.sleep(10)


if __name__ == "__main__":
    main()
