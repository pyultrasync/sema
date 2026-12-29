"""By-hand survivorship-free month-end US common-stock universe from 1998-01.

For every complete calendar month since START_MONTH, a domestic common stock
(primary class or single class) is in that month's universe when it has a price
row in the month, its last unadjusted close clears MIN_UNADJUSTED_PRICE and its
mean daily dollar volume clears MIN_DOLLAR_VOLUME. Delisted names stay in every
month they traded, so the universe carries no survivorship bias.

The result, and a copy of the listing metadata it read (LISTING_SOURCE, same as-of
and pull date), are always saved; this module reads no settings itself.
"""
from __future__ import annotations

import datetime

import pandas as pd

from ai_sema import sharadar_export, snapshot_store, universe

SNAPSHOT_SOURCE = "us-month-end-universe"
START_MONTH = "1998-01"
MIN_UNADJUSTED_PRICE = 5.0
MIN_DOLLAR_VOLUME = 1_000_000.0
TICKERS_TABLE = "SHARADAR/TICKERS"
# "Domestic Common Stock Secondary Class" and every other category are excluded.
COMMON_STOCK_CATEGORIES = frozenset(
    {"Domestic Common Stock", "Domestic Common Stock Primary Class"}
)
SECTOR_UNKNOWN = "Unknown"
LISTING_COLUMNS = ("ticker", "category", "sector", "isdelisted", "lastpricedate")
PRICE_COLUMNS = ("ticker", "date", "close", "volume", "closeunadj")
COLUMNS = ("month", "ticker", "sector", "close_unadj", "dollar_volume", "last_price_date")
REFUSAL_REASONS = ("provider-error", "snapshot-exists")
LISTING_SOURCE = "us-listing-metadata"
LISTING_METADATA_COLUMNS = ("ticker", "category", "firstpricedate", "lastpricedate")


class UniverseBuildError(Exception):
    """A build was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class SharadarUniverseProvider:
    """Sharadar listings and one SEP date-range pull per month via universe._fetch_table (or the SEP bulk export when AI_SEMA_SHARADAR_EXPORT is on)."""

    def __init__(self, cache_dir=None) -> None:
        self._sep = sharadar_export.SepMonthPrices(cache_dir)

    def listings(self) -> pd.DataFrame:
        return universe._fetch_table(TICKERS_TABLE, table="SEP")

    def month_prices(self, first: datetime.date, last: datetime.date) -> pd.DataFrame:
        return self._sep.month(first, last)


def _months(pulled_on: datetime.date) -> list[tuple[datetime.date, datetime.date]]:
    """(first day, last day) of every month from START_MONTH through the last complete month."""
    year, month = (int(part) for part in START_MONTH.split("-"))
    current = datetime.date(year, month, 1)
    stop = pulled_on.replace(day=1)
    months = []
    while current < stop:
        following = (current + datetime.timedelta(days=32)).replace(day=1)
        months.append((current, following - datetime.timedelta(days=1)))
        current = following
    return months


def _require(frame: pd.DataFrame, columns, what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise UniverseBuildError("provider-error", f"{what} missing columns {missing}")


def _eligible(listings: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Map each common-stock ticker to (sector, last_price_date); "" for live names."""
    eligible: dict[str, tuple[str, str]] = {}
    for row in listings.itertuples(index=False):
        if str(row.category) not in COMMON_STOCK_CATEGORIES:
            continue
        sector = "" if pd.isna(row.sector) else str(row.sector).strip()
        last_price_date = ""
        if str(row.isdelisted).upper() == "Y":
            last_price_date = pd.Timestamp(row.lastpricedate).date().isoformat()
        eligible[str(row.ticker)] = (sector or SECTOR_UNKNOWN, last_price_date)
    return eligible


def build_universe(provider, pulled_on: datetime.date, listings: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (month, ticker) that clears both floors, sorted by (month, ticker)."""
    listings = provider.listings() if listings is None else listings
    _require(listings, LISTING_COLUMNS, "listings")
    eligible = _eligible(listings)
    rows = []
    for first, last in _months(pulled_on):
        prices = provider.month_prices(first, last)
        if prices.empty:
            continue
        _require(prices, PRICE_COLUMNS, f"prices for {first:%Y-%m}")
        prices = prices[prices["ticker"].isin(list(eligible))]
        for ticker, group in prices.groupby("ticker", sort=True):
            group = group.sort_values("date")
            close_unadj = float(group["closeunadj"].iloc[-1])
            dollar_volume = float((group["close"] * group["volume"]).mean())
            if close_unadj < MIN_UNADJUSTED_PRICE or dollar_volume < MIN_DOLLAR_VOLUME:
                continue
            sector, last_price_date = eligible[ticker]
            rows.append(
                (first.strftime("%Y-%m"), ticker, sector, close_unadj, dollar_volume, last_price_date)
            )
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    return frame.sort_values(["month", "ticker"]).reset_index(drop=True)


def build_and_save(
    provider_factory=None,
    *,
    root=snapshot_store.DEFAULT_ROOT,
    pulled_on: datetime.date | None = None,
) -> str:
    """Build the universe and save it; every refusal is a one-line UniverseBuildError."""
    day = pulled_on or datetime.date.today()
    provider = (provider_factory or SharadarUniverseProvider)()
    try:
        listings = provider.listings()
        frame = build_universe(provider, day, listings)
    except UniverseBuildError:
        raise
    except Exception as exc:
        raise UniverseBuildError("provider-error", " ".join(f"{type(exc).__name__}: {exc}".split()))
    as_of = _months(day)[-1][1]
    try:
        name = snapshot_store.save_snapshot(
            frame, source=SNAPSHOT_SOURCE, as_of=as_of, pulled_on=day, root=root
        )
        snapshot_store.save_snapshot(
            listings.reindex(columns=list(LISTING_METADATA_COLUMNS)).reset_index(drop=True),
            source=LISTING_SOURCE, as_of=as_of, pulled_on=day, root=root,
        )
    except snapshot_store.SnapshotExistsError as exc:
        raise UniverseBuildError("snapshot-exists", " ".join(str(exc).split()))
    return name


def load_listing_metadata(as_of: datetime.date, root=snapshot_store.DEFAULT_ROOT) -> tuple[str, pd.DataFrame]:
    """The newest listing-metadata copy saved for universe as-of ``as_of``: (name, frame)."""
    if type(as_of) is not datetime.date:
        raise TypeError(f"as_of must be a datetime.date, got {type(as_of).__name__}")
    names = [
        n
        for n in snapshot_store.list_snapshots(root)
        if n.split(snapshot_store.NAME_SEPARATOR)[:2] == [LISTING_SOURCE, as_of.isoformat()]
    ]
    if not names:
        raise snapshot_store.SnapshotNotFoundError(
            f"no {LISTING_SOURCE} snapshot for as-of {as_of.isoformat()} under {root}"
        )
    return names[-1], snapshot_store.load_snapshot(names[-1], root)
