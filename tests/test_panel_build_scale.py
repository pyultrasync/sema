"""Hermetic full-universe scale test for month_end_returns.build_panel on synthetic input."""
import datetime
import time

import numpy as np
import pandas as pd

from ai_sema import month_end_returns, month_end_universe

# Sized from the 2026-11-04 production universe snapshot: 920159 rows, 12893 tickers,
# 346 months (1998-01 through 2026-10), 1886-3590 names per month.
TICKERS = 12893
MONTHS = 346
PER_MONTH = 2700
BOUND_SECONDS = 45
ACTIVE = "2026-10-30"
DELISTED = "2009-12-31"


def _months():
    pairs, first = [], datetime.date(1998, 1, 1)
    for _ in range(MONTHS):
        following = datetime.date(first.year + first.month // 12, first.month % 12 + 1, 1)
        pairs.append((first, following - datetime.timedelta(days=1)))
        first = following
    return pairs


def _universe():
    tickers = ["T%05d" % n for n in range(TICKERS)]
    last_price_date = [DELISTED if n % 97 == 0 else ACTIVE for n in range(TICKERS)]
    fill = {"month": "1998-01", "sector": "Technology", "close_unadj": 50.0, "dollar_volume": 2_000_000.0}
    data = {**fill, "ticker": tickers, "last_price_date": last_price_date}
    return pd.DataFrame({c: data[c] for c in month_end_universe.COLUMNS}, columns=list(month_end_universe.COLUMNS))


class FakeProvider:
    def __init__(self, months):
        rng = np.random.default_rng(0)
        self.frames = {}
        for i, (first, last) in enumerate(months):
            start = (i * (TICKERS - PER_MONTH)) // MONTHS
            tickers = ["T%05d" % n for n in range(start, start + PER_MONTH)]
            self.frames[first.strftime("%Y-%m")] = pd.DataFrame({
                "ticker": tickers * 2,
                "date": [first.isoformat()] * PER_MONTH + [last.isoformat()] * PER_MONTH,
                "closeadj": rng.uniform(5.0, 500.0, 2 * PER_MONTH),
            })

    def month_prices(self, first, last):
        return self.frames[first.strftime("%Y-%m")]

    def proxy_prices(self, first, last):
        proxies = [month_end_returns.SP500_PROXY, month_end_returns.NASDAQ100_PROXY]
        return pd.DataFrame({"ticker": proxies, "date": [last.isoformat()] * 2, "closeadj": [100.0, 200.0]})


def test_full_universe_build_under_bound():
    months = _months()
    universe = _universe()
    provider = FakeProvider(months)
    started = time.perf_counter()
    panel = month_end_returns.build_panel(provider, universe, months)
    elapsed = time.perf_counter() - started
    assert elapsed < BOUND_SECONDS, f"build_panel took {elapsed:.1f}s at full-universe scale"
    assert panel.shape[0] == MONTHS
    assert panel.shape[1] == 3 * (universe["ticker"].nunique() + 2)
    assert panel["delisted"][month_end_returns.STOCK_ROLE]["T00097"].any()
    assert panel["delisted"].to_numpy().any()
