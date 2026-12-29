"""Point-in-time finance news ingestion.

Fetches and normalizes RSS/Atom finance headlines into timestamp-sorted,
no-look-ahead records. The feed parser (feedparser) is isolated behind a single
private boundary so it can be mocked in tests without any network call.
"""
from __future__ import annotations

import calendar
import os
from typing import Optional, Sequence

# Comma-separated list of feed URLs; overrides DEFAULT_FEEDS when set.
FEEDS_ENV_VAR = "NEWS_FEEDS"

# Sane finance default feeds used when neither feed_urls nor NEWS_FEEDS is set.
DEFAULT_FEEDS: tuple[str, ...] = (
    "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://feeds.content.dowjones.io/public/rss/mw_topstories",
)


def get_feed_urls() -> list[str]:
    """Return the feed URLs to fetch.

    Reads a comma-separated list from the ``NEWS_FEEDS`` environment variable.
    Falls back to ``DEFAULT_FEEDS`` when the variable is unset or empty after
    stripping.
    """
    raw = os.environ.get(FEEDS_ENV_VAR, "")
    urls = [part.strip() for part in raw.split(",") if part.strip()]
    return urls or list(DEFAULT_FEEDS)


def _parse_feed(url: str):
    """Provider boundary: the ONLY function that talks to feedparser.

    feedparser is imported lazily so importing this module (and mocking this
    boundary in tests) never requires the network or the feedparser package.
    """
    import feedparser

    return feedparser.parse(url)


def _entry_timestamp(entry) -> Optional[float]:
    """Return an epoch float for an entry, or None if not parseable.

    Precedence: ``published_parsed`` then ``updated_parsed`` (both struct_time
    in UTC as produced by feedparser). Converted via ``calendar.timegm``.
    """
    for key in ("published_parsed", "updated_parsed"):
        value = entry.get(key) if hasattr(entry, "get") else getattr(entry, key, None)
        if value:
            try:
                return float(calendar.timegm(value))
            except (TypeError, ValueError):
                continue
    return None


def _feed_source(parsed, url: str) -> str:
    """Return the feed-level title, falling back to the feed URL."""
    feed = getattr(parsed, "feed", None)
    title = ""
    if feed is not None:
        title = feed.get("title", "") if hasattr(feed, "get") else getattr(feed, "title", "")
    title = (title or "").strip()
    return title or url


def fetch_news(
    feed_urls: Optional[Sequence[str]] = None,
    since: Optional[float] = None,
) -> list[dict]:
    """Fetch and normalize finance headlines into sorted records.

    Each record is a dict with keys: ``title``, ``summary``, ``published_ts``
    (epoch float), ``source``, ``link``. Records are sorted ascending by
    ``published_ts``. Entries with no parseable published/updated timestamp are
    dropped. When ``since`` is provided, only records with
    ``published_ts >= since`` are returned.
    """
    urls = list(feed_urls) if feed_urls is not None else get_feed_urls()
    records: list[dict] = []
    for url in urls:
        parsed = _parse_feed(url)
        source = _feed_source(parsed, url)
        for entry in getattr(parsed, "entries", []) or []:
            ts = _entry_timestamp(entry)
            if ts is None:
                continue
            if since is not None and ts < since:
                continue
            get = entry.get if hasattr(entry, "get") else (lambda k, d="": getattr(entry, k, d))
            records.append(
                {
                    "title": (get("title", "") or ""),
                    "summary": (get("summary", "") or ""),
                    "published_ts": ts,
                    "source": source,
                    "link": (get("link", "") or ""),
                }
            )
    records.sort(key=lambda r: r["published_ts"])
    return records
