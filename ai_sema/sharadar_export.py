"""SHARADAR/SEP daily prices through the Nasdaq Data Link bulk export.

One export per calendar year replaces the twelve paged month reads of the
month-end builds and the refresh. It is off unless AI_SEMA_SHARADAR_EXPORT is
on; with it off SepMonthPrices.month makes exactly the paged
universe._fetch_table call the providers made before.

The export is requested, polled for a bounded time, downloaded into the system
temp directory, read into a frame shaped like the paged read and deleted. All
network traffic goes through _http_get. No message carries the query or the key.
An HTTP error status refuses as one RuntimeError line, 'SHARADAR/SEP export HTTP
<status>: <reply>'. The reply is collapsed to single spaces, has the key redacted
and is capped at REPLY_MAX_CHARS.
"""
from __future__ import annotations

import datetime
import http.client
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from ai_sema import tsmom_backtest, universe

EXPORT_ENV = "AI_SEMA_SHARADAR_EXPORT"
EXPORT_URL = "https://data.nasdaq.com/api/v3/datatables/SHARADAR/SEP.json"
READY_STATUS = "fresh"
PENDING_STATUSES = frozenset({"creating", "regenerating"})
MAX_WAIT_SECONDS = 900
POLL_SECONDS = 30
DATE_COLUMNS = ("date", "lastupdated")
STRING_COLUMNS = ("ticker",)
TMP_PREFIX = "sema-sep-export-"
REPLY_MAX_CHARS = 300
REDACTED = "[redacted]"

# Seams for the bounded wait.
_sleep = time.sleep
_clock = time.monotonic


def export_enabled() -> bool:
    """True only when AI_SEMA_SHARADAR_EXPORT is one of tsmom_backtest's on values."""
    return os.environ.get(EXPORT_ENV, "").strip().lower() in tsmom_backtest._STORE_ON_VALUES


def _http_get(url: str) -> bytes:
    """The only network seam."""
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def _http_refusal(exc: urllib.error.HTTPError, api_key: str) -> RuntimeError:
    """One-line refusal: status plus the collapsed, key-redacted reply capped at REPLY_MAX_CHARS."""
    try:
        body = exc.read() or b""
    except (OSError, http.client.HTTPException):
        body = b""
    reply = " ".join(body.decode("utf-8", errors="replace").split())
    if api_key:
        reply = reply.replace(api_key, REDACTED)
    reply = reply[:REPLY_MAX_CHARS]
    message = f"SHARADAR/SEP export HTTP {exc.code}: {reply}" if reply else f"SHARADAR/SEP export HTTP {exc.code}"
    if api_key:
        message = message.replace(api_key, REDACTED)
    return RuntimeError(message)


def _get(url: str, api_key: str) -> bytes:
    """_http_get, with an HTTP error status turned into the one-line _http_refusal."""
    try:
        return _http_get(url)
    except urllib.error.HTTPError as exc:
        raise _http_refusal(exc, api_key) from None


def _export_link(first: datetime.date, last: datetime.date, api_key: str) -> str:
    """Request the export and poll until its download link is ready, for at most MAX_WAIT_SECONDS."""
    query = EXPORT_URL + "?" + urllib.parse.urlencode(
        {
            "date.gte": first.isoformat(),
            "date.lte": last.isoformat(),
            "qopts.export": "true",
            "api_key": api_key,
        }
    )
    start = _clock()
    while True:
        reply = json.loads(_get(query, api_key))
        try:
            file = reply["datatable_bulk_download"]["file"]
            status = file["status"]
        except (KeyError, TypeError):
            raise RuntimeError("unintelligible SHARADAR/SEP export reply") from None
        if status == READY_STATUS:
            link = file.get("link") if isinstance(file, dict) else None
            if isinstance(link, str) and link:
                return link
            raise RuntimeError("unintelligible SHARADAR/SEP export reply")
        if status in PENDING_STATUSES:
            if _clock() - start >= MAX_WAIT_SECONDS:
                raise RuntimeError(
                    f"SHARADAR/SEP export for {first}..{last} not ready after {MAX_WAIT_SECONDS}s"
                )
            _sleep(POLL_SECONDS)
            continue
        raise RuntimeError(f"unrecognised SHARADAR/SEP export status {status!r}")


def _read_zip(path: Path) -> pd.DataFrame:
    """Read the single CSV in the export zip into a frame shaped like the paged read."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise RuntimeError(f"SHARADAR/SEP export holds {len(names)} files, expected 1")
        frame = pd.read_csv(zf.open(names[0]), dtype=str, keep_default_na=False)
    missing = [c for c in ("ticker", "date") if c not in frame.columns]
    if missing:
        raise RuntimeError(f"SHARADAR/SEP export missing columns {missing}")
    for column in frame.columns:
        if column in DATE_COLUMNS:
            if len(frame):
                codes, uniques = pd.factorize(frame[column])
                parsed = pd.Series(uniques).map(datetime.date.fromisoformat).apply(pd.to_datetime)
                frame[column] = pd.Series(parsed.to_numpy()[codes], index=frame.index)
            else:
                frame[column] = frame[column].map(datetime.date.fromisoformat).apply(pd.to_datetime)
        elif column not in STRING_COLUMNS:
            frame[column] = frame[column].where(frame[column] != "").astype("float64")
    frame.index.name = str(frame.index.name)
    return frame


def fetch_window(first: datetime.date, last: datetime.date) -> pd.DataFrame:
    """Every SEP row dated first..last (inclusive, within one calendar year) via one export."""
    if first > last or first.year != last.year:
        raise ValueError(f"export window {first}..{last} must lie within one calendar year")
    api_key = universe._api_key()
    link = _export_link(first, last, api_key)
    with tempfile.TemporaryDirectory(prefix=TMP_PREFIX) as tmp:
        path = Path(tmp) / "SHARADAR_SEP.zip"
        path.write_bytes(_get(link, api_key))
        return _read_zip(path)


class SepMonthPrices:
    """One month of SEP prices: the paged read, or a slice of the year's export when the switch is on.

    With cache_dir set, each finished one-year export is kept as <year>.pkl and reused.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._year = None
        self._frame = None
        self._cache_dir = cache_dir

    def month(self, first: datetime.date, last: datetime.date) -> pd.DataFrame:
        if not export_enabled():
            return universe._fetch_table(
                universe.SEP_TABLE, date={"gte": first.isoformat(), "lte": last.isoformat()}
            )
        if first.year != self._year:
            self._frame = self._window(first.year)
            self._year = first.year
        dates = self._frame["date"]
        part = self._frame[(dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))].reset_index(drop=True)
        part.index.name = str(part.index.name)
        return part

    def _window(self, year: int) -> pd.DataFrame:
        """The year's export; with cache_dir set, read from or written atomically to cache_dir/<year>.pkl."""
        first, last = datetime.date(year, 1, 1), datetime.date(year, 12, 31)
        if self._cache_dir is None:
            return fetch_window(first, last)
        path = self._cache_dir / f"{year}.pkl"
        if path.is_file():
            return pd.read_pickle(path)
        frame = fetch_window(first, last)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pd.to_pickle(frame, tmp)
        os.replace(tmp, path)
        return frame
