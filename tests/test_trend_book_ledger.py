"""The forward ledger: one unaltered trend book per calendar month, never back-filled or repaired."""
import datetime
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_sema import ledger, tsmom, trend_book_ledger, trend_book_store as store

Outcome = trend_book_ledger.Outcome
SOURCE = "synthetic-source"
WEIGHTS = {"SPY": 0.1 + 0.2, "TLT": -1 / 3, "GLD": 0.0, "EEM": 1e-17}
CHANGED = {"SPY": 0.9, "TLT": 0.1}
DAY = datetime.date(2026, 3, 10)


def _entries(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _entry(day, weights):
    return {"date": day.isoformat(), "source": SOURCE, "weights": weights}


def _record(path, asof, weights=WEIGHTS, today=None):
    return trend_book_ledger.record_book(path, asof, SOURCE, weights, today=today or asof)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "direct" / "ledger.jsonl"


class Daily:
    """The daily path's clock and synthetic build."""

    def __init__(self):
        self.today = DAY
        self.weights = WEIGHTS
        self.fail = False
        self.builds = 0

    def build(self, *, asof, source):
        assert (asof, source) == (self.today, SOURCE)
        self.builds += 1
        if self.fail:
            raise RuntimeError("build down")
        return dict(self.weights)

    @property
    def path(self):
        return store.DEFAULT_ROOT.parent / store.LEDGER_NAME


@pytest.fixture
def daily(tmp_path, monkeypatch):
    state = Daily()
    monkeypatch.setattr(store, "DEFAULT_ROOT", tmp_path / "trend-books")
    monkeypatch.setattr(store, "_today", lambda: state.today)
    monkeypatch.setattr(tsmom, "book_price_source", lambda: SOURCE)
    monkeypatch.setattr(tsmom, "todays_book", state.build)
    return state


def test_many_calls_in_one_month_keep_first_book(path):
    first = datetime.date(2026, 3, 2)
    assert _record(path, first) is Outcome.RECORDED
    before = path.read_bytes()
    for day in (2, 3, 17, 31):
        asof = datetime.date(2026, 3, day)
        assert _record(path, asof, {"SPY": day / 100}) is Outcome.ALREADY_RECORDED
    assert path.read_bytes() == before
    assert _entries(path) == [_entry(first, WEIGHTS)]


def test_next_month_appends_and_keeps_earlier_bytes(path):
    _record(path, datetime.date(2026, 3, 31))
    before = path.read_bytes()
    april = datetime.date(2026, 4, 1)
    assert _record(path, april, CHANGED) is Outcome.RECORDED
    after = path.read_bytes()
    assert after.startswith(before)
    assert after.count(b"\n") == before.count(b"\n") + 1
    assert _entries(path)[-1] == _entry(april, CHANGED)


@pytest.mark.parametrize(
    "asof", [datetime.date(2026, 2, 28), datetime.date(2025, 3, 10)], ids=["last-month", "last-year"]
)
def test_past_month_refused(path, asof):
    assert _record(path, asof, today=DAY) is Outcome.REFUSED_PAST_MONTH
    assert not path.exists()
    assert _record(path, DAY) is Outcome.RECORDED
    before = path.read_bytes()
    assert _record(path, asof, today=DAY) is Outcome.REFUSED_PAST_MONTH
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "asof", [datetime.date(2026, 4, 1), datetime.date(2026, 3, 11)], ids=["next-month", "same-month"]
)
def test_future_date_refused(path, asof):
    assert _record(path, asof, today=DAY) is Outcome.REFUSED_FUTURE_DATE
    assert not path.exists()


def test_entry_round_trips_exactly(path):
    _record(path, DAY)
    [entry] = _entries(path)
    assert entry == {"date": "2026-03-10", "source": SOURCE, "weights": WEIGHTS}
    assert set(entry["weights"]) == {"SPY", "TLT", "GLD", "EEM"}
    for ticker, weight in WEIGHTS.items():
        assert entry["weights"][ticker] == weight


@pytest.mark.parametrize(
    "weights", [{}, {"SPY": float("nan")}, {"SPY": "0.5"}], ids=["empty", "nan", "text"]
)
def test_unrecordable_book_raises(path, weights):
    with pytest.raises(ValueError):
        _record(path, DAY, weights)
    assert not path.exists()


@pytest.mark.parametrize(
    "tail",
    [b'{"date": "2026-0', b"junk\n", b"\n", b"{}\n", b"\xff\n"],
    ids=["partial", "junk", "blank", "no-keys", "not-utf8"],
)
def test_unreadable_ledger_reported_and_untouched(daily, caplog, tail):
    # The valid entry is last month's, so only the bad tail can stop this month's append.
    _record(daily.path, datetime.date(2026, 2, 10))
    broken = daily.path.read_bytes() + tail
    daily.path.write_bytes(broken)

    with pytest.raises(trend_book_ledger.LedgerUnreadable):
        _record(daily.path, DAY)
    assert daily.path.read_bytes() == broken

    with caplog.at_level(logging.WARNING, logger=store.__name__):
        record = store.current_book()
    assert record == store.TrendBook(DAY, SOURCE, WEIGHTS)
    assert any(
        r.name == store.__name__ and r.levelno == logging.WARNING and "forward ledger" in r.getMessage()
        for r in caplog.records
    )
    assert daily.path.read_bytes() == broken
    assert list(daily.path.parent.glob("*.corrupt.*")) == []


def test_concurrent_calls_append_one_entry(path):
    books = [{"SPY": i / 16} for i in range(16)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = list(pool.map(lambda book: _record(path, DAY, book), books))
    assert outcomes.count(Outcome.RECORDED) == 1
    assert outcomes.count(Outcome.ALREADY_RECORDED) == 15
    assert _entries(path) == [_entry(DAY, books[outcomes.index(Outcome.RECORDED)])]


def test_daily_path_records_by_default(daily):
    record = store.current_book()
    assert _entries(daily.path) == [
        {"date": record.date.isoformat(), "source": record.source, "weights": record.book}
    ]
    assert record == store.TrendBook(DAY, SOURCE, WEIGHTS)
    before = daily.path.read_bytes()

    store.current_book()
    assert daily.path.read_bytes() == before

    daily.today = datetime.date(2026, 3, 11)
    daily.weights = CHANGED
    assert store.current_book().book == CHANGED
    assert daily.path.read_bytes() == before


def test_daily_path_survives_failed_write_and_retries(daily, monkeypatch):
    def full_disk(path, data):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(ledger, "_write_bytes", full_disk)
        assert store.current_book() == store.TrendBook(DAY, SOURCE, WEIGHTS)
        assert not daily.path.exists()

    store.current_book()
    assert daily.builds == 1  # the retry was served from the stored book
    assert _entries(daily.path) == [_entry(DAY, WEIGHTS)]


def test_daily_path_refuses_last_months_stale_book(daily):
    march, april = datetime.date(2026, 3, 31), datetime.date(2026, 4, 1)
    daily.today = march
    store.current_book()
    before = daily.path.read_bytes()

    daily.today = april
    daily.fail = True
    record = store.current_book()
    assert (record.date, record.stale) == (march, True)
    assert daily.path.read_bytes() == before

    daily.fail = False
    daily.weights = CHANGED
    assert store.current_book().date == april
    assert daily.path.read_bytes().startswith(before)
    assert _entries(daily.path) == [_entry(march, WEIGHTS), _entry(april, CHANGED)]
