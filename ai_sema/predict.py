"""On-demand win-probability report for a single ticker (US or Canada).

Thin I/O adapter over ai_sema.win_probability: fetches daily closes (US via
market_data / yfinance-Sharadar, Canada via EODHD when the symbol carries an
exchange suffix like ``.TO``), then returns a calibrated P(win) for each horizon plus
whether the model's out-of-sample forecasts beat the up-rate known at the time
(``has_skill``), so the bot can be honest about whether the number is a forecast.
"""
from __future__ import annotations

import datetime

from ai_sema import win_probability as wp

HORIZON_LABELS: dict[int, str] = {
    wp.SHORT_HORIZON: "15-30d",
    wp.LONG_HORIZON: "30-60d",
}


def _fetch_closes(ticker: str, lookback_days: int = 2600) -> list[float]:
    """Daily closes for a US or Canada symbol. Canada = any symbol with an exchange
    suffix (contains '.'), routed through EODHD; everything else via market_data."""
    if "." in ticker:
        from ai_sema import eodhd

        end = datetime.date.today()
        start = (end - datetime.timedelta(days=lookback_days)).isoformat()
        rows = eodhd.fetch_eod_closes(ticker, start, end.isoformat())
        if not rows:
            return []
        ordered = sorted(rows, key=lambda kv: kv[0])
        return [float(c) for _, c in ordered]
    from ai_sema.market_data import fetch_index_history

    series = fetch_index_history(ticker, lookback_days)
    return [float(x) for x in series]


def predict_ticker(
    ticker: str,
    horizons: tuple[int, ...] = (wp.SHORT_HORIZON, wp.LONG_HORIZON),
    lookback_days: int = 2600,
) -> dict:
    """Return {ticker, market, rows}. Each row: {horizon, label, p_win, auc, brier,
    has_skill, base_rate, n_oos}. p_win/auc are None when history is insufficient.

    Skill is estimated with a coarse walk-forward (few folds) to keep the command
    responsive; the point estimate uses the full history.
    """
    ticker = ticker.strip().upper()
    market = "canada" if "." in ticker else "us"
    closes = _fetch_closes(ticker, lookback_days)
    rows: list[dict] = []
    for h in horizons:
        row = {
            "horizon": h,
            "label": HORIZON_LABELS.get(h, f"{h}td"),
            "p_win": None,
            "auc": None,
            "brier": None,
            "has_skill": False,
            "base_rate": None,
            "n_oos": 0,
        }
        if len(closes) >= 800:
            rep = wp.walk_forward_win_prob(closes, horizon=h, train=1008, test=252, step=252)
            row.update(
                auc=rep.auc,
                brier=rep.brier,
                has_skill=rep.has_skill,
                base_rate=rep.base_rate,
                n_oos=rep.n_oos,
            )
            row["p_win"] = wp.predict_win_prob(closes, horizon=h)
        rows.append(row)
    return {"ticker": ticker, "market": market, "rows": rows, "n_bars": len(closes)}
