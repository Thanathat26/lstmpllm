"""Crypto news & Fear/Greed scraper: RSS -> HTTP/BS4 -> optional lazy Selenium fallback."""

from __future__ import annotations

import argparse
import calendar
import email.utils
import enum
import html
import json
import logging
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Callable, Sequence

if not hasattr(enum, "StrEnum"):

    class _StrEnum(str, enum.Enum):
        pass

    enum.StrEnum = _StrEnum  # type: ignore[attr-defined]

from sentiment_worker.dedup import compute_content_hash
from shared.config import Settings
from shared.db import beat_heartbeat, connect_postgres, connect_redis
from shared.redis_keys import KEY_FEAR_GREED, seen_news_key

logger = logging.getLogger(__name__)

HEARTBEAT_SERVICE = "collector_news"
MIN_BODY_CHARS = 120
SEEN_NEWS_TTL_SEC = 7 * 24 * 3600  # 7 days
FNG_CACHE_TTL_SEC = 86400  # 24 hours
FNG_LATEST_URL = "https://api.alternative.me/fng/?limit=1"
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; AutonomeTradingBot/1.0)"

INSERT_NEWS_RAW_SQL = """
INSERT INTO news_raw (content_hash, source, url, title, body, published_at)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (content_hash) DO NOTHING
"""

UPSERT_FEAR_GREED_SQL = """
INSERT INTO fear_greed (ts, value, classification)
VALUES (%s, %s, %s)
ON CONFLICT (ts) DO UPDATE SET
    value = EXCLUDED.value,
    classification = EXCLUDED.classification,
    fetched_at = NOW()
"""

_ISO_TZ_NO_COLON_RE = re.compile(r"([+-]\d{2})(\d{2})$")
_NUMERIC_TS_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_COMMON_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y",
    "%d-%b-%Y %H:%M:%S",
)


def parse_utc_datetime(
    raw: Any,
    *,
    now: datetime | None = None,
    reject_future: bool = False,
) -> datetime | None:
    """Normalize diverse date/timestamp representations into a strict UTC datetime."""
    if raw is None:
        return None

    dt: datetime | None = None

    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, time.struct_time):
        dt = datetime.fromtimestamp(calendar.timegm(raw), tz=timezone.utc)
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        ts_val = float(raw)
        if abs(ts_val) >= 1e11:
            ts_val /= 1000.0
        try:
            dt = datetime.fromtimestamp(ts_val, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None

        if _NUMERIC_TS_RE.match(text):
            ts_val = float(text)
            if abs(ts_val) >= 1e11:
                ts_val /= 1000.0
            try:
                dt = datetime.fromtimestamp(ts_val, tz=timezone.utc)
            except (OverflowError, OSError, ValueError):
                return None

        if dt is None:
            iso_candidate = text
            if iso_candidate.endswith(("Z", "z")):
                iso_candidate = iso_candidate[:-1] + "+00:00"
            elif iso_candidate.upper().endswith(" UTC"):
                iso_candidate = iso_candidate[:-4].strip() + "+00:00"
            iso_candidate = _ISO_TZ_NO_COLON_RE.sub(r"\1:\2", iso_candidate)
            try:
                dt = datetime.fromisoformat(iso_candidate)
            except ValueError:
                pass

        if dt is None:
            try:
                dt = email.utils.parsedate_to_datetime(text)
            except (TypeError, ValueError, IndexError):
                pass

        if dt is None:
            for fmt in _COMMON_DATE_FORMATS:
                try:
                    dt = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue

    if dt is None:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    if reject_future:
        ref_now = now if now is not None else datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        else:
            ref_now = ref_now.astimezone(timezone.utc)
        if dt > ref_now:
            return None

    return dt


def fetch_url_text(
    url: str,
    timeout: float = 15.0,
    headers: dict[str, str] | None = None,
) -> str:
    """Fetch URL content as text using lazy httpx or stdlib urllib.request fallback."""
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)

    try:
        import httpx

        resp = httpx.get(url, headers=req_headers, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        return resp.text
    except ImportError:
        req = urllib.request.Request(url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read().decode(charset, errors="replace")


def fetch_url_json(
    url: str,
    timeout: float = 15.0,
    headers: dict[str, str] | None = None,
) -> Any:
    """Fetch and decode JSON from URL."""
    raw = fetch_url_text(url, timeout=timeout, headers=headers)
    return json.loads(raw)


class _StdlibHTMLTextParser(HTMLParser):
    """Lightweight stdlib HTML text & article/<p> extractor when bs4 is unavailable."""

    _IGNORED_TAGS = frozenset({"script", "style", "noscript", "nav", "footer", "header", "aside"})

    def __init__(self) -> None:
        super().__init__()
        self._ignored_depth = 0
        self._article_depth = 0
        self._in_p = False
        self._current_p: list[str] = []
        self._article_chunks: list[str] = []
        self.article_paragraphs: list[str] = []
        self.all_paragraphs: list[str] = []
        self.all_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._IGNORED_TAGS:
            self._ignored_depth += 1
            return
        if self._ignored_depth > 0:
            return
        if t == "article":
            self._article_depth += 1
        elif t == "p":
            self._in_p = True
            self._current_p = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._IGNORED_TAGS:
            if self._ignored_depth > 0:
                self._ignored_depth -= 1
            return
        if self._ignored_depth > 0:
            return
        if t == "p" and self._in_p:
            text = " ".join("".join(self._current_p).split()).strip()
            if text:
                self.all_paragraphs.append(text)
                if self._article_depth > 0:
                    self.article_paragraphs.append(text)
            self._in_p = False
            self._current_p = []
        elif t == "article" and self._article_depth > 0:
            self._article_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._ignored_depth > 0:
            return
        self.all_chunks.append(data)
        if self._article_depth > 0:
            self._article_chunks.append(data)
        if self._in_p:
            self._current_p.append(data)

    @property
    def article_text(self) -> str:
        if self.article_paragraphs:
            return "\n".join(self.article_paragraphs)
        return " ".join("".join(self._article_chunks).split()).strip()


def strip_html_text(raw_html: str) -> str:
    """Strip HTML tags from RSS summary/description snippets."""
    if not raw_html:
        return ""
    if "<" not in raw_html and "&" not in raw_html:
        return " ".join(raw_html.split()).strip()

    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return " ".join(soup.get_text(" ", strip=True).split())
    except ImportError:
        parser = _StdlibHTMLTextParser()
        parser.feed(html.unescape(raw_html))
        parser.close()
        return " ".join("".join(parser.all_chunks).split()).strip()


def extract_article_body_html(html_text: str) -> str:
    """Extract clean article text via BeautifulSoup (<article> or <p>) with stdlib fallback."""
    if not html_text or not html_text.strip():
        return ""

    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html_text, "html.parser")
        for noisy in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
            noisy.decompose()

        article = soup.find("article")
        if article is not None:
            paragraphs = [
                " ".join(p.get_text(" ", strip=True).split())
                for p in article.find_all("p")
            ]
            paragraphs = [p for p in paragraphs if p]
            if paragraphs:
                return "\n".join(paragraphs)
            fallback_article = " ".join(article.get_text(" ", strip=True).split())
            if fallback_article:
                return fallback_article

        paragraphs = [
            " ".join(p.get_text(" ", strip=True).split())
            for p in soup.find_all("p")
        ]
        paragraphs = [p for p in paragraphs if p]
        return "\n".join(paragraphs)
    except ImportError:
        parser = _StdlibHTMLTextParser()
        parser.feed(html.unescape(html_text))
        parser.close()
        if parser.article_text:
            return parser.article_text
        return "\n".join(parser.all_paragraphs)


def derive_source_name(url: str) -> str:
    """Derive short domain/source identifier from feed or article URL."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.netloc or "").lower().strip()
    if host.startswith("www."):
        host = host[4:]
    return host or "rss"


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def parse_rss_xml_stdlib(
    xml_text: str,
    source_url: str = "",
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Parse RSS 2.0 / RDF / Atom XML using stdlib xml.etree.ElementTree."""
    if not xml_text or not xml_text.strip():
        return []

    root = ET.fromstring(xml_text.strip())
    default_now = now if now is not None else datetime.now(timezone.utc)
    source = derive_source_name(source_url)
    entries: list[dict[str, Any]] = []

    for elem in root.iter():
        tag_name = _local_tag(elem.tag)
        if tag_name not in ("item", "entry"):
            continue

        title = ""
        url = ""
        raw_date = ""
        encoded_body = ""
        description_body = ""

        for child in elem:
            ctag = _local_tag(child.tag)
            text_val = (child.text or "").strip()

            if ctag == "title" and not title:
                title = strip_html_text(text_val)
            elif ctag == "link":
                href = (child.attrib.get("href") or "").strip()
                rel = (child.attrib.get("rel") or "alternate").strip().lower()
                if href:
                    if not url or rel == "alternate":
                        url = href
                elif text_val and not url:
                    url = text_val
            elif ctag == "guid" and not url and text_val.startswith(("http://", "https://")):
                url = text_val
            elif ctag in ("pubdate", "published", "updated", "date") and not raw_date:
                raw_date = text_val
            elif ctag == "encoded" and text_val:
                encoded_body = text_val
            elif ctag in ("content", "description", "summary") and text_val and not description_body:
                description_body = text_val

        if not title or not url:
            continue

        published_at = parse_utc_datetime(raw_date) or default_now
        body_raw = encoded_body or description_body
        body = strip_html_text(body_raw)

        entries.append(
            {
                "title": title,
                "url": url,
                "published_at": published_at,
                "body": body,
                "source": source,
            }
        )

    return entries


def parse_rss_xml(
    xml_text: str,
    source_url: str = "",
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Parse RSS/Atom XML via feedparser when available, falling back to stdlib ElementTree."""
    if not xml_text or not xml_text.strip():
        return []

    try:
        import feedparser
    except ImportError:
        return parse_rss_xml_stdlib(xml_text, source_url=source_url, now=now)

    parsed = feedparser.parse(xml_text)
    default_now = now if now is not None else datetime.now(timezone.utc)
    source = derive_source_name(source_url)
    entries: list[dict[str, Any]] = []

    for item in getattr(parsed, "entries", []) or []:
        title = strip_html_text(str(item.get("title") or "")).strip()
        url = str(item.get("link") or item.get("id") or "").strip()
        if not title or not url:
            continue

        pub_dt = (
            parse_utc_datetime(item.get("published_parsed"))
            or parse_utc_datetime(item.get("updated_parsed"))
            or parse_utc_datetime(item.get("published"))
            or parse_utc_datetime(item.get("updated"))
            or default_now
        )

        raw_body = ""
        content_list = item.get("content")
        if isinstance(content_list, list) and content_list:
            first = content_list[0]
            if isinstance(first, dict):
                raw_body = str(first.get("value") or "")
        if not raw_body:
            raw_body = str(item.get("summary") or item.get("description") or "")

        entries.append(
            {
                "title": title,
                "url": url,
                "published_at": pub_dt,
                "body": strip_html_text(raw_body),
                "source": source,
            }
        )

    return entries


def fetch_body_with_selenium(url: str, timeout: float = 15.0) -> str:
    """Lazy headless Selenium fallback. Never called unless enabled AND BS4 returned empty."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")

    driver = webdriver.Chrome(options=options)
    try:
        driver.set_page_load_timeout(timeout)
        driver.get(url)
        return extract_article_body_html(driver.page_source or "")
    finally:
        try:
            driver.quit()
        except Exception:
            pass


def parse_fear_greed_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Alternative.me Fear & Greed JSON response into UTC records."""
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []

    records: list[dict[str, Any]] = []
    for raw_item in items:
        if not isinstance(raw_item, dict):
            continue
        ts = parse_utc_datetime(raw_item.get("timestamp"))
        if ts is None:
            continue
        try:
            value = int(raw_item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= value <= 100):
            continue
        classification = str(
            raw_item.get("value_classification") or raw_item.get("classification") or ""
        ).strip()
        records.append(
            {
                "ts": ts,
                "value": value,
                "classification": classification,
            }
        )

    return records


def upsert_fear_greed_records(pg_conn: Any, records: Sequence[dict[str, Any]]) -> int:
    """Upsert parsed Fear & Greed entries into PostgreSQL."""
    if not records:
        return 0
    rows = [(r["ts"], int(r["value"]), str(r["classification"])) for r in records]
    with pg_conn.cursor() as cur:
        cur.executemany(UPSERT_FEAR_GREED_SQL, rows)
    pg_conn.commit()
    return len(rows)


class NewsScraper:
    """RSS news & Fear/Greed collector with Redis dedup and strict 8GB-safe fallbacks."""

    def __init__(
        self,
        settings: Settings,
        pg_conn: Any,
        redis_client: Any,
        http_fetcher: Callable[[str], str] = fetch_url_text,
        selenium_fetcher: Callable[[str], str] = fetch_body_with_selenium,
    ) -> None:
        self.settings = settings
        self.pg_conn = pg_conn
        self.redis_client = redis_client
        self.http_fetcher = http_fetcher
        self.selenium_fetcher = selenium_fetcher

    def _enrich_short_body(self, url: str, initial_body: str) -> str:
        body = (initial_body or "").strip()
        if len(body) >= MIN_BODY_CHARS or not url:
            return body

        bs4_body = ""
        try:
            html_doc = self.http_fetcher(url)
            bs4_body = extract_article_body_html(html_doc).strip()
        except Exception as exc:
            logger.warning("HTTP/BS4 fetch failed for %s: %s", url, exc)

        if bs4_body:
            if len(bs4_body) > len(body):
                return bs4_body
            return body

        # Strictly guard Selenium: only if enabled AND BS4 returned empty AND body is still empty
        if self.settings.enable_selenium_fallback and not body:
            try:
                selenium_body = self.selenium_fetcher(url).strip()
                if selenium_body:
                    return selenium_body
            except Exception as exc:
                logger.warning("Selenium fallback failed for %s: %s", url, exc)

        return body

    def scrape_feeds_once(self) -> dict[str, int]:
        inserted = 0
        skipped_seen = 0

        for feed_url in self.settings.rss_feeds:
            try:
                xml_text = self.http_fetcher(feed_url)
                entries = parse_rss_xml(xml_text, source_url=feed_url)
            except Exception as exc:
                logger.warning("Failed to fetch/parse RSS feed %s: %s", feed_url, exc)
                continue

            for entry in entries:
                title = entry["title"]
                url = entry["url"]
                content_hash = compute_content_hash(title, url)
                seen_key = seen_news_key(content_hash)

                if bool(self.redis_client.exists(seen_key)):
                    skipped_seen += 1
                    continue

                body = self._enrich_short_body(url, entry.get("body", ""))
                published_at = entry["published_at"]
                source = entry.get("source") or derive_source_name(url)

                with self.pg_conn.cursor() as cur:
                    cur.execute(
                        INSERT_NEWS_RAW_SQL,
                        (content_hash, source, url, title, body, published_at),
                    )
                self.pg_conn.commit()
                self.redis_client.set(seen_key, "1", ex=SEEN_NEWS_TTL_SEC)
                inserted += 1

        return {"inserted": inserted, "skipped_seen": skipped_seen}

    def update_fear_greed_once(self) -> dict[str, Any] | None:
        raw_text = self.http_fetcher(FNG_LATEST_URL)
        payload = json.loads(raw_text)
        records = parse_fear_greed_payload(payload)
        if not records:
            return None

        upsert_fear_greed_records(self.pg_conn, records)
        latest = max(records, key=lambda r: r["ts"])
        cache_obj = {
            "value": latest["value"],
            "classification": latest["classification"],
            "ts": latest["ts"].isoformat(),
        }
        self.redis_client.set(KEY_FEAR_GREED, json.dumps(cache_obj), ex=FNG_CACHE_TTL_SEC)
        return cache_obj

    def poll_once(self) -> dict[str, Any]:
        news_stats = self.scrape_feeds_once()
        fng_latest: dict[str, Any] | None = None
        try:
            fng_latest = self.update_fear_greed_once()
        except Exception as exc:
            logger.warning("Failed to update Fear & Greed Index: %s", exc)
            try:
                if not getattr(self.pg_conn, "closed", True):
                    self.pg_conn.rollback()
            except Exception:
                pass

        beat_heartbeat(
            self.redis_client,
            HEARTBEAT_SERVICE,
            self.settings.heartbeat_ttl_sec,
        )
        return {
            "inserted": news_stats["inserted"],
            "skipped_seen": news_stats["skipped_seen"],
            "fear_greed": fng_latest,
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crypto RSS news and Fear & Greed scraper")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single scrape cycle and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args(argv)
    settings = Settings.from_env()

    pg_conn = connect_postgres(settings)
    redis_client = connect_redis(settings)
    scraper = NewsScraper(
        settings=settings,
        pg_conn=pg_conn,
        redis_client=redis_client,
    )

    try:
        if args.once:
            result = scraper.poll_once()
            logger.info("Single news scrape completed: %s", result)
            return

        logger.info(
            "Starting news scraper (%d feeds, poll=%ss, selenium_fallback=%s)",
            len(settings.rss_feeds),
            settings.news_poll_sec,
            settings.enable_selenium_fallback,
        )
        while True:
            try:
                if getattr(pg_conn, "closed", False):
                    pg_conn = connect_postgres(settings)
                    scraper.pg_conn = pg_conn
                scraper.poll_once()
            except Exception:
                logger.exception("Error during news scraping cycle")
                try:
                    if not getattr(pg_conn, "closed", True):
                        pg_conn.rollback()
                except Exception:
                    logger.debug("Rollback failed after news scraper error", exc_info=True)
            time.sleep(max(1, settings.news_poll_sec))
    finally:
        try:
            pg_conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
