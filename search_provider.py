import logging
import re
import time
from urllib.parse import quote

import httpx
from bs4 import BeautifulSoup


class AirportSearchProvider:
    KEYWORDS = [
        "airport security",
        "TSA",
        "customs border airport",
        "airport police",
        "flightline security",
        "airfield",
        "aviation security",
        "port of entry",
    ]
    AVIATION_TERMS = (
        "airport",
        "tsa",
        "terminal",
        "airfield",
        "flightline",
        "aviation",
        "customs",
        "hangar",
        "runway",
        "boarding",
    )

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger(__name__)
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept-Language": "en-US,en;q=0.9",
        }

    @staticmethod
    def _extract_dvids_id(url: str) -> str | None:
        match = re.search(r"/video/(\d+)", url)
        if match:
            return match.group(1)
        match = re.search(r"/video[^/]*/(\d+)", url)
        return match.group(1) if match else None

    def _fetch_search_page(self, keyword: str) -> list[dict]:
        url = f"https://www.dvidshub.net/search?q={quote(keyword)}&type=video"
        try:
            response = httpx.get(url, headers=self.headers, timeout=30, follow_redirects=True)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            self.logger.warning("DVIDS search failed for %r: %s", keyword, exc)
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        candidates = []
        for link in soup.select('a[href*="/video/"]'):
            href = link.get("href")
            if not href:
                continue
            if href.startswith("/"):
                href = "https://www.dvidshub.net" + href
            dvids_id = self._extract_dvids_id(href)
            if not dvids_id:
                continue

            card = link.find_parent(["article", "div"])
            title = link.get_text(" ", strip=True)
            description = ""
            if card:
                description_node = card.select_one(
                    "[class*='description'], [class*='summary'], [class*='caption']"
                )
                if description_node:
                    description = description_node.get_text(" ", strip=True)
                if not title or len(title) > 300:
                    heading = card.find(["h1", "h2", "h3", "h4"])
                    title = heading.get_text(" ", strip=True) if heading else title

            combined = f"{title}\n{description}".lower()
            if not any(term in combined for term in self.AVIATION_TERMS):
                continue

            candidates.append(
                {
                    "dvids_id": dvids_id,
                    "url": href,
                    "title": title.strip() or f"DVIDS Aviation Video {dvids_id}",
                    "description": description.strip(),
                }
            )
        return candidates

    def fetch_candidate_videos(self) -> list[dict]:
        unique = {}
        for keyword in self.KEYWORDS:
            for candidate in self._fetch_search_page(keyword):
                combined = (
                    f"{candidate['title']}\n{candidate['description']}"
                ).lower()
                if not any(term in combined for term in self.AVIATION_TERMS):
                    continue
                unique.setdefault(candidate["dvids_id"], candidate)
            time.sleep(1)

        if not unique:
            self.logger.info("No new airport videos found")
        return list(unique.values())
