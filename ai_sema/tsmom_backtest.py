"""Backtest for the monthly cross-asset TSMOM book.

No performance figure is published in this repository and no licensed prices are included. With
``--live`` the module fetches the 17-ETF monthly panel (Sharadar SFP adjusted closes, your own key
in SHARADAR_API_KEY), aligns it on the common month-ends across every ETF (the ETFs have different
inception dates, so alignment is required for ``tsmom.backtest`` to index them correctly), runs the
no-look-ahead ``tsmom.backtest``, and computes annualized Sharpe, the t-stat of the mean monthly
return, max drawdown, and annualized return:

    python -m ai_sema.tsmom_backtest --live --start 2006-01-01 --end 2026-06-30

There is no free-source backtest yet.

``compute_stats`` and ``backtest_stats`` are pure and network-free; the offline
test-suite pins their output on seeded synthetic prices.
"""
from __future__ import annotations

import argparse
import datetime
import math
import os
import statistics
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import pandas as pd

from ai_sema import holdout, snapshot_store, tsmom
from ai_sema.experiment_registry import ExperimentRegistry

# Trend-backtest provider-boundary setting; unset or empty means no pin.
SNAPSHOT_PIN_ENV = "AI_SEMA_SNAPSHOT_PIN"
SNAPSHOT_SOURCE = "tsmom-panel"
_STORE_ON_VALUES = frozenset({"1", "true", "yes", "on"})
TREND_HYPOTHESIS = "tsmom-backtest"  # hypothesis named on holdout checks; equals experiment_runner.TREND_KIND


@dataclass(frozen=True)
class FinalEvaluationMark:
    """Explicit opt-in for a pinned run that crosses the holdout; recorded once in the registry."""

    experiment_id: str
    holdout_id: str
    verdict: str


def _pinned_name() -> str | None:
    """The snapshot name in AI_SEMA_SNAPSHOT_PIN, or None when unset/empty."""
    return os.environ.get(SNAPSHOT_PIN_ENV, "").strip() or None


def compute_stats(returns: Sequence[float], periods_per_year: int = tsmom.PERIODS_PER_YEAR) -> dict:
    """Performance stats for a per-period return series. PURE, network-free.

    Returns annualized ``sharpe`` (mean/stdev * sqrt(ppy), sample stdev), ``t_stat``
    of the mean per-period return (mean / (stdev/sqrt(n))), ``max_drawdown`` (<= 0),
    ``ann_return`` (geometric), and ``n_periods``. Degenerate inputs (n < 2 or zero
    variance) yield zeros rather than raising.
    """
    r = [float(x) for x in returns]
    n = len(r)
    if n < 2:
        return {"sharpe": 0.0, "t_stat": 0.0, "max_drawdown": 0.0, "ann_return": 0.0, "n_periods": n}
    mean = statistics.fmean(r)
    sd = statistics.stdev(r)
    if sd > 0.0:
        sharpe = (mean / sd) * math.sqrt(periods_per_year)
        t_stat = mean / (sd / math.sqrt(n))
    else:
        sharpe = 0.0
        t_stat = 0.0
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for x in r:
        equity *= 1.0 + x
        if equity > peak:
            peak = equity
        if peak > 0.0:
            dd = equity / peak - 1.0
            if dd < max_dd:
                max_dd = dd
    years = n / periods_per_year
    if equity > 0.0 and years > 0.0:
        ann_return = equity ** (1.0 / years) - 1.0
    else:
        ann_return = -1.0
    return {
        "sharpe": sharpe,
        "t_stat": t_stat,
        "max_drawdown": max_dd,
        "ann_return": ann_return,
        "n_periods": n,
    }


def backtest_stats(panel: Mapping[str, Sequence[float]], periods_per_year: int = tsmom.PERIODS_PER_YEAR, **kw) -> dict:
    """Run ``tsmom.backtest`` on an aligned monthly panel and summarize it. PURE."""
    returns = tsmom.backtest(dict(panel), periods_per_year=periods_per_year, **kw)
    return compute_stats(returns, periods_per_year)


def _aligned_monthly_panel(
    etfs: Sequence[str],
    start: str,
    end: str,
    fetch_table: Callable | None = None,
    pulled_on: datetime.date | None = None,
    snapshot_root: Path | None = None,
) -> tuple[dict[str, list[float]], list[str]]:
    """Fetch each ETF's daily SFP closes, resample to month-end, and align on the
    common set of months across ALL ETFs (inner join). Returns (panel, month_keys)
    where every panel series has len == len(month_keys), chronologically ordered.

    Alignment is essential: the 17 ETFs have different inception dates, and
    ``tsmom.backtest`` indexes every series at the same integer t. Injecting
    ``fetch_table`` (defaults to ``universe._fetch_table``) keeps this testable.
    AI_SEMA_SNAPSHOT_PIN serves the named snapshot with no provider call
    (SnapshotNotFoundError if absent, no fallback); each non-empty live pull is saved as a
    snapshot keyed by ``end`` (as-of) and ``pulled_on`` (default today), and the first is kept.
    """
    root = snapshot_store.DEFAULT_ROOT if snapshot_root is None else snapshot_root
    pin = _pinned_name()
    if pin is not None:
        frame = snapshot_store.load_snapshot(pin, root)
        return {etf: frame[etf].tolist() for etf in frame.columns}, list(frame.index)
    from ai_sema import universe

    ft = fetch_table or universe._fetch_table
    monthly_by_etf: dict[str, dict[str, float]] = {}
    for etf in etfs:
        frame = ft(universe.SFP_TABLE, ticker=etf, date={"gte": start, "lte": end})
        if len(frame) == 0 or universe.SEP_DATE_COL not in frame.columns or universe.SFP_CLOSE_COL not in frame.columns:
            continue
        frame = frame.sort_values(universe.SEP_DATE_COL, ascending=True)
        month_close: dict[str, float] = {}
        for d, c in zip(list(frame[universe.SEP_DATE_COL]), list(frame[universe.SFP_CLOSE_COL])):
            month_close[str(d)[:7]] = float(c)
        monthly_by_etf[etf] = month_close

    if not monthly_by_etf:
        return {}, []
    common = set.intersection(*(set(m) for m in monthly_by_etf.values()))
    keys = sorted(common)
    panel = {etf: [m[k] for k in keys] for etf, m in monthly_by_etf.items()}
    snapshot_store.save_snapshot(
        pd.DataFrame(panel, index=keys),
        source=SNAPSHOT_SOURCE,
        as_of=datetime.date.fromisoformat(end),
        pulled_on=datetime.date.today() if pulled_on is None else pulled_on,
        root=root,
        keep_existing=True,
    )
    return panel, keys


def run(
    start: str,
    end: str | None = None,
    etfs: Sequence[str] = tsmom.TSMOM_ETFS,
    fetch_table: Callable | None = None,
    *,
    final_evaluation: FinalEvaluationMark | None = None,
    holdout_policy_path: Path = holdout.DEFAULT_POLICY_PATH,
    registry: ExperimentRegistry | None = None,
) -> dict:
    """Fetch the real aligned panel and return {stats, panel, months, coverage}.

    Network-touching (Sharadar) unless ``fetch_table`` is injected.

    A pinned run (AI_SEMA_SNAPSHOT_PIN) is checked against the declared holdout over the requested window and the requested plus served tickers. A crossing raises holdout.HoldoutCrossingError unless ``final_evaluation`` is given, in which case it is recorded once via ``registry`` (default ExperimentRegistry()).
    """
    import datetime

    if end is None:
        end = datetime.date.today().isoformat()
    panel, keys = _aligned_monthly_panel(etfs, start, end, fetch_table=fetch_table)
    crossing = None
    if _pinned_name() is not None:
        crossing = holdout.check_crossing(
            holdout.load_holdout_policy(holdout_policy_path),
            datetime.date.fromisoformat(start),
            datetime.date.fromisoformat(end),
            set(etfs) | set(panel),
            hypothesis=TREND_HYPOTHESIS,
        )
        if crossing.crosses and final_evaluation is None:
            raise holdout.HoldoutCrossingError(crossing.reasons)
    stats = backtest_stats(panel) if panel else compute_stats([])
    if crossing is not None and crossing.crosses:
        (ExperimentRegistry() if registry is None else registry).record_final_evaluation(
            final_evaluation.experiment_id, final_evaluation.holdout_id, stats, final_evaluation.verdict
        )
    return {
        "stats": stats,
        "panel": panel,
        "months": keys,
        "coverage": {"requested": len(etfs), "retrieved": len(panel)},
        "window": {"start": keys[0] if keys else None, "end": keys[-1] if keys else None},
    }


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=(
            "Backtest the monthly TSMOM book on freshly fetched prices, with your own data key. "
            "No performance figure is published in this repository."
        )
    )
    p.add_argument("--start", default="2006-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--dump-fixture", default=None, help="write the aligned panel to this JSON path")
    p.add_argument("--live", action="store_true", default=False, help="fetch live Sharadar data (network) and run the backtest")
    return p.parse_args(argv)


def main(argv=None) -> None:
    import json

    args = _parse_args(argv)
    if not args.live:
        raise SystemExit("ai_sema.tsmom_backtest: no live run requested; pass --live, with --end to fix the window, to fetch Sharadar data and run the backtest.")
    result = run(args.start, args.end)
    s = result["stats"]
    cov = result["coverage"]
    win = result["window"]
    print(f"Aligned window: {win['start']} .. {win['end']}  ({s['n_periods']} months)")
    print(f"Coverage: {cov['retrieved']}/{cov['requested']} ETFs")
    print(f"Sharpe (ann):   {s['sharpe']:.3f}")
    print(f"t-stat (mean):  {s['t_stat']:.3f}")
    print(f"Max drawdown:   {s['max_drawdown']:.3f}")
    print(f"Ann. return:    {s['ann_return']:.3f}")
    if args.dump_fixture:
        with open(args.dump_fixture, "w") as fh:
            json.dump({"months": result["months"], "panel": result["panel"]}, fh)
        print(f"Wrote fixture: {args.dump_fixture}")


if __name__ == "__main__":
    main()
