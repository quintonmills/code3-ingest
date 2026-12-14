import fcntl
import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "agent_config" / "channels.json"
DEFAULT_CHANNELS = {
    "airport": {
        "label": "Airport Bodycam", "badge": "AIRPORT", "badge_color": "#3B82F6",
        "search_url": "https://youtube.com",
        "persona_hint": "Aviation security, TSA checkpoints, gate incidents, and airport police encounters.",
        "profile_dir": "profiles/airport",
    },
    "traffic": {
        "label": "Traffic Stops", "badge": "TRAFFIC", "badge_color": "#EF4444",
        "search_url": "https://youtube.com",
        "persona_hint": "Window-side police traffic stops, roadside interactions, DUI checks, and patrol encounters.",
        "profile_dir": "profiles/traffic",
    },
}
logger = logging.getLogger(__name__)

def channel_tags(channel_id: str) -> str:
    if channel_id == "airport":
        return "#bodycam#bodycamfootage#policebodycam#arrest#airportbodycam#airport"
    if channel_id == "traffic":
        return "#bodycam#bodycamfootage#policebodycam#arrest#trafficstop#trafficstops"
    raise ValueError(f"Unknown channel: {channel_id}")


def _legacy_profile_in_use(path: Path) -> bool:
    lock = path / "SingletonLock"
    if not lock.is_symlink():
        return False
    match = re.search(r"-(\d+)$", os.readlink(lock))
    if not match:
        raise RuntimeError(f"Cannot determine whether {lock} is in use")
    try:
        os.kill(int(match.group(1)), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def initialize_channels() -> dict:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with (CONFIG_PATH.parent / ".channels.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not CONFIG_PATH.exists():
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=CONFIG_PATH.parent, delete=False) as temp:
                    temp_path = Path(temp.name)
                    json.dump(DEFAULT_CHANNELS, temp, indent=2)
                    temp.write("\n")
                os.replace(temp_path, CONFIG_PATH)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        channels = load_channels()
        legacy = BASE_DIR / "chrome_profile"
        target = BASE_DIR / "profiles" / "airport"
        if legacy.is_dir() and not target.exists():
            if _legacy_profile_in_use(legacy):
                logger.warning("Stop the legacy Chrome session to migrate chrome_profile to profiles/airport")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(prefix=".airport-migration-", dir=target.parent))
                try:
                    shutil.copytree(
                        legacy, temporary / "profile",
                        ignore=shutil.ignore_patterns("SingletonLock", "SingletonCookie", "SingletonSocket", "RunningChromeVersion"),
                        symlinks=True,
                    )
                    (temporary / "profile").rename(target)
                finally:
                    shutil.rmtree(temporary)
        return channels


def load_channels() -> dict:
    if not CONFIG_PATH.exists():
        return initialize_channels()
    channels = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for channel_id, defaults in DEFAULT_CHANNELS.items():
        if channel_id not in channels or any(key not in channels[channel_id] for key in defaults):
            raise ValueError(f"Invalid channel configuration for {channel_id}")
        if not isinstance(channels[channel_id]["profile_dir"], str) or not channels[channel_id]["profile_dir"]:
            raise ValueError(f"Invalid profile directory for {channel_id}")
    profiles = [
        (BASE_DIR / channels[channel_id]["profile_dir"]).resolve()
        for channel_id in DEFAULT_CHANNELS
    ]
    if profiles[0] == profiles[1]:
        raise ValueError("Airport and traffic channels must use different browser profiles")
    return channels


def get_channel(channel_id: str) -> dict:
    channels = load_channels()
    if channel_id not in DEFAULT_CHANNELS or channel_id not in channels:
        raise ValueError(f"Unknown channel: {channel_id}")
    return channels[channel_id]


def profile_path(channel_id: str) -> Path:
    profile = Path(get_channel(channel_id)["profile_dir"])
    return profile if profile.is_absolute() else BASE_DIR / profile


def migrate_legacy_jobs(staging_dir: Path) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    with (BASE_DIR / ".processing.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for folder in staging_dir.iterdir():
            if not folder.is_dir() or not re.fullmatch(r"[A-Za-z0-9_-]{11}", folder.name):
                continue
            destination = staging_dir / "airport" / folder.name
            if destination.exists():
                raise RuntimeError(f"Cannot migrate {folder}: {destination} already exists")
            destination.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(destination)
