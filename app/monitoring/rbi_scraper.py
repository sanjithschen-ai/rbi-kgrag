"""RBI portal scraper.

Three sources, each yielding (title, pdf_url) pairs:
  * Master Directions  — https://rbi.org.in (daily)
  * Notifications      — every 30 min
  * Circulars          — hourly

Strategy: try plain ``requests`` first (cheap); if the page looks JS-rendered
or the request is blocked, fall back to headless Selenium. Both paths share
one BeautifulSoup link-harvesting routine.
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urljoin

import requests
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

log = structlog.get_logger(__name__)

SOURCES = {
    "master_directions": "https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx",
    "notifications": "https://rbi.org.in/Scripts/NotificationUser.aspx",
    "circulars": "https://rbi.org.in/Scripts/BS_CircularIndexDisplay.aspx",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-IN,en;q=0.9",
}


@dataclass
class ScrapedDocument:
    source: str
    title: str
    pdf_url: str


class RBIScraper:
    def scrape(self, source: str) -> list[ScrapedDocument]:
        url = SOURCES[source]
        html = None
        try:
            html = self._fetch_requests(url)
        except Exception as exc:
            log.warning("scraper.requests_failed", source=source, error=str(exc)[:200])
        if not html or "<a" not in html.lower():
            try:
                html = self._fetch_selenium(url)
            except Exception as exc:
                log.error("scraper.selenium_failed", source=source, error=str(exc)[:200])
                return []
        docs = self._harvest_pdf_links(source, url, html)
        log.info("scraper.done", source=source, found=len(docs))
        return docs

    # ---------------------------------------------------------------- HTTP
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
    def _fetch_requests(self, url: str) -> str:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp.text

    # ------------------------------------------------------------ Selenium
    def _fetch_selenium(self, url: str) -> str:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options

        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        driver = webdriver.Chrome(options=opts)
        try:
            driver.set_page_load_timeout(60)
            driver.get(url)
            return driver.page_source
        finally:
            driver.quit()

    # ------------------------------------------------------------- parsing
    def _harvest_pdf_links(self, source: str, base_url: str, html: str) -> list[ScrapedDocument]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        out: list[ScrapedDocument] = []
        seen: set[str] = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if ".pdf" not in href.lower():
                continue
            absolute = urljoin(base_url, href)
            if absolute in seen:
                continue
            seen.add(absolute)
            title = a.get_text(strip=True) or absolute.rsplit("/", 1)[-1]
            out.append(ScrapedDocument(source=source, title=title[:1000], pdf_url=absolute))
        return out

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
    def download_pdf(self, url: str) -> bytes:
        resp = requests.get(url, headers=HEADERS, timeout=120)
        resp.raise_for_status()
        return resp.content
