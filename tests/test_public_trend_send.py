"""The optional public send that follows the private monthly one, driven through the CLI.

Reuses the private send's fake clock, prices and Telegram; any real connection raises.
"""
import datetime
import json

import pandas as pd
import pytest
import telegram
from telegram import error

from ai_sema import canada, ledger, trend_book_record, tsmom, universe
from ai_sema.advice_line import NOT_ADVICE_LINE
from telegram_bot import formatting, monthly_trend, public_trend
from tests import test_monthly_trend_send as private

env = private.env

CHANNEL = "@synthetic_channel"
DISCLOSURE = "Synthetic holdings disclosure for tests."
MONTH = "2026-03"
NO_DISCLOSURE = "the holdings-disclosure text PUBLIC_TREND_DISCLOSURE is empty"
BAD_DESTINATION = "PUBLIC_TREND_CHAT_ID is not one chat id or @channel name"
PAID = tsmom.BOOK_PRICE_SOURCE
KEYLESS = tsmom.KEYLESS_PRICE_SOURCE


@pytest.fixture
def public(env, monkeypatch):
    monkeypatch.setenv("PUBLIC_TREND_CHAT_ID", CHANNEL)
    monkeypatch.setenv("PUBLIC_TREND_DISCLOSURE", DISCLOSURE)
    return env


def _set(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def _public_markers(env):
    return sorted(p.name for p in (env.ledger.parent / public_trend.SENT_DIR_NAME).glob("*.json"))


def _public_texts(env):
    return [text for chat_id, text in env.attempts if chat_id != private.CHAT_ID]


def _private_count(env):
    return sum(chat_id == private.CHAT_ID for chat_id, _ in env.attempts)


def _assert_private_only(env):
    entry = private._entries(env)[-1]
    changes = formatting.format_side_changes(private._entries(env), entry)
    report = trend_book_record.report_lines(env.ledger, env.today)
    assert env.attempts == [(private.CHAT_ID, monthly_trend._message(entry, changes, report))]
    assert private._markers(env) == [f"{MONTH}.json"]
    assert _public_markers(env) == []


def _refused(reason, sent="sent"):
    return f"trend-send: {MONTH} {sent}; public: refused, nothing sent: {reason}\n"


def _seed(env, *entries):
    env.ledger.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")


def _entry(date, source=PAID, weights=None):
    return {"date": date, "source": source, "weights": weights or {"SPY": 0.1, "TLT": -0.2}}


def _fail_public_send(monkeypatch, env, exc):
    """Only sends to the public destination fail; returns the working client."""
    working = telegram.Bot

    class FailingBot(working):
        async def send_message(self, *, chat_id, text):
            if chat_id == private.CHAT_ID:
                await super().send_message(chat_id=chat_id, text=text)
                return
            env.attempts.append((chat_id, text))
            raise exc

    monkeypatch.setattr(telegram, "Bot", FailingBot)
    return working


@pytest.mark.parametrize("value", [None, "", " "])
def test_no_destination_leaves_the_private_send_unchanged(public, monkeypatch, value):
    _set(monkeypatch, "PUBLIC_TREND_CHAT_ID", value)
    assert private._run() == "trend-send: 2026-03 sent\n"
    assert private._run() == "trend-send: 2026-03 already sent\n"
    _assert_private_only(public)


@pytest.mark.parametrize(
    "setting, chat_id", [(CHANNEL, CHANNEL), ("-1001234567890", -1001234567890)]
)
def test_one_public_message_over_two_runs(public, monkeypatch, setting, chat_id):
    monkeypatch.setenv("PUBLIC_TREND_CHAT_ID", setting)
    first, second = private._run(), private._run()
    assert first == "trend-send: 2026-03 sent; public: 2026-03 sent\n"
    assert second == (
        "trend-send: 2026-03 already sent; public: 2026-03 was already sent or attempted\n"
    )
    assert [to for to, _ in public.delivered] == [private.CHAT_ID, chat_id]
    assert public.attempts == public.delivered
    assert _public_markers(public) == [f"{MONTH}.json"]


def test_message_parts_appear_in_order(public):
    for month in (3, 4, 5):
        public.today = datetime.date(2026, month, 11)
        private._run()
    texts = _public_texts(public)
    assert len(texts) == 3
    lines = texts[-1].split("\n")
    entry = private._entries(public)[-1]
    report = trend_book_record.report_lines(public.ledger, public.today, book_only=True)
    assert "months priced: 1" in report

    assert lines[0] == public_trend.EXPERIMENTAL_LINE
    assert lines[1] == "United States cross-asset trend book of 2026-05-11"
    assert lines[2] == "Figures: no performance figure is published in this repository."
    position = 2
    for expected in [*report, DISCLOSURE, NOT_ADVICE_LINE]:
        position = lines.index(expected, position + 1)
    assert position == len(lines) - 1
    assert texts[-1].count(NOT_ADVICE_LINE) == 1

    positions = lines[4 : lines.index("", 4)]
    assert entry["weights"]
    assert sorted(positions) == sorted(
        f"{'LONG' if w >= 0 else 'SHORT'} {t} [{tsmom.ETF_CLUSTER[t]}]  {w * 100:+.2f}%"
        for t, w in entry["weights"].items()
    )


@pytest.mark.parametrize("value", [None, "", " \t "])
def test_empty_disclosure_is_refused_until_it_is_set(public, monkeypatch, value):
    _set(monkeypatch, "PUBLIC_TREND_DISCLOSURE", value)
    assert private._run() == _refused(NO_DISCLOSURE)
    _assert_private_only(public)

    monkeypatch.setenv("PUBLIC_TREND_DISCLOSURE", DISCLOSURE)
    private._run()
    assert len(_public_texts(public)) == 1
    assert _private_count(public) == 1


@pytest.mark.parametrize(
    "entries, reason",
    [
        (
            [_entry("2026-03-05", KEYLESS)],
            f"the 2026-03 book was built from the free keyless price source ({KEYLESS})",
        ),
        (
            [_entry("2026-02-10", KEYLESS), _entry("2026-03-05")],
            f"the 2026-02 book was built from the free keyless price source ({KEYLESS})",
        ),
        (
            [_entry("2026-03-05", "synthetic source")],
            "the 2026-03 book has a missing or unrecognised price source",
        ),
        (
            [_entry("2026-03-05", weights={"SPY": 0.1, "XIU.TO": 0.1})],
            "the 2026-03 book holds a ticker outside the United States trend book",
        ),
    ],
    ids=["keyless-now", "keyless-earlier", "unrecognised", "canadian-ticker"],
)
def test_uncleared_book_is_refused(public, monkeypatch, entries, reason):
    monkeypatch.setattr(trend_book_record, "_closes", lambda *args: {})
    _seed(public, *entries)
    assert private._run() == _refused(reason)
    _assert_private_only(public)


def test_missing_source_is_refused(public):
    entry = _entry("2026-03-05")
    del entry["source"]
    with pytest.raises(public_trend.PublicSendRefused, match="missing or unrecognised"):
        public_trend._check_entries([entry])

    _seed(public, entry)
    public.sent.mkdir(parents=True)
    (public.sent / f"{MONTH}.json").write_text("{}\n", encoding="utf-8")
    assert private._run() == _refused(f"{public.ledger}:1: not a trend book entry", "already sent")
    assert public.attempts == []
    assert _public_markers(public) == []


@pytest.mark.parametrize("value", ["@one,@two", "1,2", "channel", "@"])
def test_anything_but_one_destination_is_refused(public, monkeypatch, value):
    monkeypatch.setenv("PUBLIC_TREND_CHAT_ID", value)
    assert private._run() == _refused(BAD_DESTINATION)
    _assert_private_only(public)


def test_no_canadian_sizing_or_sell_content(public, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the public send must not use this")

    monkeypatch.setattr(canada, "canada_basket_rows", forbidden)
    monkeypatch.setattr(tsmom, "long_only_basket", forbidden)
    monkeypatch.setattr(tsmom, "sell_advice", forbidden)
    private._run()
    (sent,) = _public_texts(public)

    extra = {"canada": {"XIU.TO": 0.5}, "budget": "$4000", "sell": ["SELL SPY"]}
    report = trend_book_record.report_lines(public.ledger, public.today, book_only=True)
    composed = public_trend._compose({**_entry("2026-03-05"), **extra}, [], report, DISCLOSURE, "")
    for text in (sent, composed):
        for word in (".TO", "Canada", "$", "SELL", "sell", "budget"):
            assert word not in text


def test_long_record_is_shortened_or_refused(public, monkeypatch):
    weights = {etf: 0.05 for etf in tsmom.TSMOM_ETFS}
    seeded = [
        _entry(f"{year}-{month:02d}-10", weights=weights)
        for year in range(2020, 2026)
        for month in range(1, 13)
    ]
    assert len(seeded) == 72
    _seed(public, *seeded)
    monkeypatch.setenv("PUBLIC_TREND_DISCLOSURE", "x" * 5000)
    assert private._run() == _refused("the message does not fit one Telegram message")
    _assert_private_only(public)

    monkeypatch.setenv("PUBLIC_TREND_DISCLOSURE", DISCLOSURE)
    private._run()
    (text,) = _public_texts(public)
    lines = text.split("\n")
    assert len(text.encode("utf-16-le")) // 2 <= monthly_trend.MESSAGE_LIMIT
    assert public_trend.ROWS_LEFT_OUT in lines
    assert "start date: 2020-01-10" in lines
    report = trend_book_record.report_lines(public.ledger, public.today, book_only=True)
    (total,) = [line for line in report if line.startswith("total ")]
    assert total in lines
    assert lines[-2:] == [DISCLOSURE, NOT_ADVICE_LINE]


def test_rejected_public_send_can_go_out_later(public, monkeypatch):
    working = _fail_public_send(monkeypatch, public, error.Forbidden("synthetic detail"))
    assert private._run() == _refused("Telegram rejected the message (Forbidden)")
    assert private._markers(public) == [f"{MONTH}.json"]
    assert _public_markers(public) == []

    monkeypatch.setattr(telegram, "Bot", working)
    assert private._run() == "trend-send: 2026-03 already sent; public: 2026-03 sent\n"
    assert [to for to, _ in public.delivered] == [private.CHAT_ID, CHANNEL]
    assert _private_count(public) == 1
    assert _public_markers(public) == [f"{MONTH}.json"]


def test_unconfirmed_public_send_is_not_retried(public, monkeypatch):
    working = _fail_public_send(monkeypatch, public, error.TimedOut("synthetic detail"))
    assert private._run() == (
        "trend-send: 2026-03 sent; "
        "public: 2026-03 send is unconfirmed (TimedOut) and is not retried\n"
    )
    assert private._markers(public) == _public_markers(public) == [f"{MONTH}.json"]
    attempts = list(public.attempts)
    assert [to for to, _ in attempts] == [private.CHAT_ID, CHANNEL]

    monkeypatch.setattr(telegram, "Bot", working)
    private._run()
    assert public.attempts == attempts


def test_unwritable_public_marker_sends_nothing_publicly(public, monkeypatch):
    original = ledger.append_records

    def append_records(records, path=None):
        if path is not None and public_trend.SENT_DIR_NAME in str(path):
            raise OSError("disk full")
        return original(records, path=path)

    monkeypatch.setattr(ledger, "append_records", append_records)
    assert private._run() == (
        "trend-send: 2026-03 sent; public: failed, nothing sent (OSError)\n"
    )
    _assert_private_only(public)


CREDIT = "Synthetic data credit for tests."
RECORD_DAYS = ("2026-02-11", "2026-03-11", "2026-04-09", "2026-05-07")
RECORD_CLOSES = {
    "SPY": (503.17, 512.39, 548.83, 531.29),
    "TLT": (91.43, 88.61, 84.27, 86.93),
    "GLD": (201.57, 214.73, 231.19, 247.91),
    "DBMF": (None, 27.83, 29.47, 28.19),
}
RECORD_BOOKS = (
    ("2026-02-10", {"SPY": 0.3, "TLT": 0.1}),
    ("2026-03-10", {"SPY": 0.5, "TLT": -0.4}),
    ("2026-04-08", {"SPY": 0.2, "GLD": 0.3}),
    ("2026-05-06", {"SPY": 0.25, "TLT": -0.15}),
)
# Written out from the code before the public text was separated; never regenerate it.
PRIVATE_TEXT = """\
Trend book of 2026-05-06 (prices: SHARADAR/SFP)
📈 Cross-asset trend (TSMOM) diversifier — 2 positions
Figures: no performance figure is published in this repository.
Regime: mixed — 1 long / 1 short
Exposure by class: bond -15%, eq +25%

LONG SPY [eq]  +25.00%
SHORT TLT [bond]  -15.00%

Diversifier sleeve — size to your own risk; not a stock picker.

Side changes since the 2026-04 book:
GLD: long → not held
TLT: not held → short

Trend book live forward record (not a backtest)
start date: 2026-02-10
months priced: 2
book return is after 0.05% cost on turnover; the first book is bought from cash
both columns use closes adjusted for distributions, from the first close after each entry

month    from        to                book        DBMF  source
2026-02  not priced: missing price for DBMF from SHARADAR/SFP (2026-02-11 to 2026-03-11)
2026-03  2026-03-11  2026-04-09     +5.480%     +5.893%  SHARADAR/SFP
2026-04  2026-04-09  2026-05-07     +1.480%     -4.343%  SHARADAR/SFP
total                               +7.042%     +1.294%  compounded over the priced months

2026-05: still open, left out of the rows, the count and the total
This is research output, not investment advice, and nothing is traded for you."""


@pytest.fixture
def recorded(public, monkeypatch):
    """A ledger of four books priced from the fixed closes above."""

    def fetch_table(table, /, *, ticker, date):
        rows = [row for row in zip(RECORD_DAYS, RECORD_CLOSES[ticker]) if row[1] is not None]
        return pd.DataFrame(rows, columns=["date", "closeadj"])

    monkeypatch.setattr(universe, "_fetch_table", fetch_table)
    public.today = datetime.date(2026, 5, 20)
    _seed(public, *(_entry(date, weights=weights) for date, weights in RECORD_BOOKS))
    return public


@pytest.mark.parametrize("credit", [None, CREDIT])
def test_private_text_is_unchanged(recorded, monkeypatch, credit):
    _set(monkeypatch, "PUBLIC_TREND_DATA_CREDIT", credit)
    private._run()
    assert recorded.attempts[0] == (private.CHAT_ID, PRIVATE_TEXT)


@pytest.mark.parametrize("shortened", [False, True])
@pytest.mark.parametrize("credit", [None, " ", CREDIT])
def test_public_text_holds_the_books_own_record_only(recorded, monkeypatch, shortened, credit):
    disclosure = "x" * 3200 if shortened else DISCLOSURE
    monkeypatch.setenv("PUBLIC_TREND_DISCLOSURE", disclosure)
    _set(monkeypatch, "PUBLIC_TREND_DATA_CREDIT", credit)
    private._run()
    (text,) = _public_texts(recorded)
    lines = text.split("\n")
    assert (public_trend.ROWS_LEFT_OUT in lines) == shortened
    assert len(text.encode("utf-16-le")) // 2 <= monthly_trend.MESSAGE_LIMIT

    assert lines[0] == "This is an experimental research signal."
    assert not [line for line in lines if "Sharpe" in line]
    assert "Figures: no performance figure is published in this repository." in lines
    assert "LONG SPY [eq]  +25.00%" in lines
    assert "SHORT TLT [bond]  -15.00%" in lines
    start = lines.index("Side changes since the 2026-04 book:")
    assert lines[start + 1 : start + 4] == ["GLD: long → not held", "TLT: not held → short", ""]
    (total,) = [line for line in lines if line.startswith("total ")]
    assert total.split() == ["total", "+7.042%", "compounded", "over", "the", "priced", "months"]
    if not shortened:
        assert ["month", "from", "to", "book"] in [line.split() for line in lines]
        assert [line.split() for line in lines if line.startswith("2026-0")][:3] == [
            ["2026-02", "not", "priced:", "missing", "price"],
            ["2026-03", "2026-03-11", "2026-04-09", "+5.480%"],
            ["2026-04", "2026-04-09", "2026-05-07", "+1.480%"],
        ]

    for word in (
        "dbmf", "benchmark", "validated", "out-of-sample", "sharadar", "sfp", "data source"
    ):
        assert word not in text.lower()
    assert "+1.294%" not in text
    for ticker, prices in RECORD_CLOSES.items():
        closes = [close for close in prices if close is not None]
        for close in closes:
            assert f"{close:.2f}" not in text, ticker
        for start, end in zip(closes, closes[1:]):
            for digits in (1, 2, 3):
                assert f"{abs(end / start - 1):.{digits}%}" not in text, ticker

    shown = [CREDIT] if credit == CREDIT else []
    assert lines[lines.index(disclosure) - 1 - len(shown) :] == [
        "", *shown, disclosure, NOT_ADVICE_LINE
    ]


# Written out from the code before the side changes were added; never regenerate them.
FIRST_PRIVATE_TEXT = """\
Trend book of 2026-05-06 (prices: SHARADAR/SFP)
📈 Cross-asset trend (TSMOM) diversifier — 2 positions
Figures: no performance figure is published in this repository.
Regime: mixed — 1 long / 1 short
Exposure by class: bond -15%, eq +25%

LONG SPY [eq]  +25.00%
SHORT TLT [bond]  -15.00%

Diversifier sleeve — size to your own risk; not a stock picker.

Trend book live forward record (not a backtest)
start date: 2026-05-06
months priced: 0
book return is after 0.05% cost on turnover; the first book is bought from cash
both columns use closes adjusted for distributions, from the first close after each entry

2026-05: still open, left out of the rows, the count and the total
This is research output, not investment advice, and nothing is traded for you."""
FIRST_PUBLIC_TEXT = """\
This is an experimental research signal.
United States cross-asset trend book of 2026-05-06
Figures: no performance figure is published in this repository.

LONG SPY [eq]  +25.00%
SHORT TLT [bond]  -15.00%

Trend book live forward record (not a backtest)
start date: 2026-05-06
months priced: 0
book return is after 0.05% cost on turnover; the first book is bought from cash
returns use closes adjusted for distributions, from the first close after each entry

2026-05: still open, left out of the rows, the count and the total

Synthetic holdings disclosure for tests.
This is research output, not investment advice, and nothing is traded for you."""


def _both_texts(env, *entries):
    """Seed the ledger, run once in May 2026 and return the private and the public text."""
    env.today = datetime.date(2026, 5, 20)
    _seed(env, *entries)
    private._run()
    assert [to for to, _ in env.delivered] == [private.CHAT_ID, CHANNEL]
    return [text for _, text in env.delivered]


def test_side_changes_name_the_earlier_recorded_book(public):
    """The months between the two books are skipped, and only changed sides are listed."""
    before = {"SPY": 0.1, "TLT": -0.2, "GLD": 0.1, "QQQ": 0.1, "DBC": 0.0, "USO": 0.0}
    after = {"SPY": -0.1, "TLT": 0.2, "QQQ": 0.3, "USO": 0.1, "EEM": -0.1}
    texts = _both_texts(
        public,
        _entry("2026-01-10", weights={"SHY": 0.1}),
        _entry("2026-02-10", weights=before),
        _entry("2026-05-06", weights=after),
    )
    section = (
        "\n\nSide changes since the 2026-02 book:\n"
        "EEM: not held → short\n"
        "GLD: long → not held\n"
        "SPY: long → short\n"
        "TLT: short → long\n"
        "USO: not held → long\n\n"
    )
    for text in texts:
        assert text.count(section) == 1
        assert text.count(" → ") == 5


def test_unchanged_sides_give_one_line(public):
    texts = _both_texts(
        public,
        _entry("2026-04-08", weights={"SPY": 0.1, "TLT": -0.2}),
        _entry("2026-05-06", weights={"SPY": 0.3, "TLT": -0.1}),
    )
    for text in texts:
        assert text.count("\n\nNo position changed side since the 2026-04 book.\n\n") == 1
        assert "Side changes" not in text


def test_first_book_texts_are_unchanged(public):
    texts = _both_texts(public, _entry("2026-05-06", weights={"SPY": 0.25, "TLT": -0.15}))
    assert texts == [FIRST_PRIVATE_TEXT, FIRST_PUBLIC_TEXT]


def test_longest_side_changes_fit_the_public_message(public):
    first, *others = tsmom.TSMOM_ETFS
    history = [
        _entry(f"{year}-{month:02d}-10", weights={etf: 0.05 for etf in tsmom.TSMOM_ETFS})
        for year in range(2020, 2026)
        for month in range(1, 13)
    ]
    text = _both_texts(
        public,
        *history,
        _entry("2026-04-08", weights={first: -0.05}),
        _entry("2026-05-06", weights={etf: -0.05 for etf in others}),
    )[1]
    assert text.count(" → ") == len(tsmom.TSMOM_ETFS)
    assert len(text.encode("utf-16-le")) // 2 <= monthly_trend.MESSAGE_LIMIT
