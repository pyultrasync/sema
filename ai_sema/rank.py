from __future__ import annotations

import argparse
import math
import statistics
from typing import Callable, Iterable, List, Mapping, Sequence

from ai_sema import delisting
from ai_sema.relative_strength import rank_universe


def _slice_simple_return(closes: Sequence[float]) -> float:
    if len(closes) >= 2 and closes[0] != 0:
        return closes[-1] / closes[0] - 1
    return 0.0


def _pit_slice_return(slice_with_none: Sequence[float | None]) -> float | None:
    """First->last simple return over the non-None observations in a PIT price slice.

    Filters out None gaps (pre-listing before IPO, post-delisting), then returns
    observed[-1] / observed[0] - 1.0. Returns None when fewer than 2 non-None
    observations are present, or when the first observed price is 0 (guard against
    division by zero).

    NOTE: true CRSP-style delisting returns are NOT separately modeled here. A
    delisting merely truncates the observable slice, so any realized loss at the
    delisting event itself is not captured — this is a known, intentional limitation.
    """
    observed = [p for p in slice_with_none if p is not None]
    if len(observed) < 2 or observed[0] == 0:
        return None
    return observed[-1] / observed[0] - 1.0


def _summarize(fold_returns: list[float], test: int) -> dict:
    fold_count = len(fold_returns)
    if fold_count == 0:
        return {
            "pooled_return": 0.0,
            "annualized": 0.0,
            "fold_returns": [],
            "mean_fold_return": 0.0,
            "median_fold_return": 0.0,
            "sharpe": 0.0,
            "worst_fold_return": 0.0,
            "fold_count": 0,
        }
    pooled = 1.0
    for r in fold_returns:
        pooled *= 1.0 + r
    pooled_return = pooled - 1.0
    total_test_bars = fold_count * test
    if pooled > 0 and total_test_bars > 0:
        annualized = pooled ** (252.0 / total_test_bars) - 1.0
    else:
        annualized = 0.0
    mean_fold_return = statistics.fmean(fold_returns)
    median_fold_return = statistics.median(fold_returns)
    if fold_count >= 2 and statistics.stdev(fold_returns) != 0.0:
        sharpe = mean_fold_return / statistics.stdev(fold_returns)
    else:
        sharpe = 0.0
    worst_fold_return = min(fold_returns)
    return {
        "pooled_return": pooled_return,
        "annualized": annualized,
        "fold_returns": fold_returns,
        "mean_fold_return": mean_fold_return,
        "median_fold_return": median_fold_return,
        "sharpe": sharpe,
        "worst_fold_return": worst_fold_return,
        "fold_count": fold_count,
    }


def cross_sectional_walk_forward(
    history: Mapping[str, Sequence[float]],
    spy: Sequence[float],
    qqq: Sequence[float],
    top_n: int = 5,
    train: int = 252,
    test: int = 63,
    step: int = 63,
    cost_bps: float = 1.0,
) -> dict:
    L = min(len(c) for c in history.values()) if history else 0
    L = min(L, len(spy), len(qqq))
    effective_top_n = max(0, min(top_n, len(history)))
    fold_returns: list[float] = []
    start = 0
    while start + train + test <= L:
        train_universe = {t: closes[start : start + train] for t, closes in history.items()}
        spy_train = spy[start : start + train]
        qqq_train = qqq[start : start + train]
        ranked = rank_universe(train_universe, spy_train, qqq_train)
        selected = [row["ticker"] for row in ranked[:effective_top_n]]
        sel_returns = [
            _slice_simple_return(history[t][start + train : start + train + test])
            for t in selected
        ]
        gross = statistics.fmean(sel_returns) if sel_returns else 0.0
        net = gross - cost_bps / 10000.0
        fold_returns.append(net)
        start += step
    return _summarize(fold_returns, test)


def pit_cross_sectional_walk_forward(
    panel: Mapping[str, Sequence[float | None]],
    membership_for: Callable[[int], Iterable[str]],
    spy: Sequence[float],
    qqq: Sequence[float],
    top_n: int = 5,
    train: int = 252,
    test: int = 63,
    step: int = 63,
    cost_bps: float = 1.0,
    delisted_in_test: Callable[[str, int, int], bool] | None = None,
    delist_return: float = -0.30,
) -> dict:
    """Point-in-time, survivorship-free cross-sectional walk-forward.

    For each fold, point-in-time membership is resolved as-of the LAST training
    bar via `membership_for(start + train - 1)` (no look-ahead). Among those
    members, only tickers present in `panel` whose train-window slice is gap-free
    (length == train and all non-None) are eligible; they are ranked by the reused
    `rank_universe`. Test-window returns use `_pit_slice_return`, tolerating
    pre-listing / post-delisting None gaps. cost_bps is applied per fold exactly as
    in cross_sectional_walk_forward. The summary is built by the reused `_summarize`,
    then extended with `avg_eligible` (mean eligible count over folds, 0.0 when no
    folds) and `dropped_selections` (total count of selected tickers whose test slice
    yielded no observable return, i.e. _pit_slice_return returned None).
    """
    L = min((len(c) for c in panel.values()), default=0)
    L = min(L, len(spy), len(qqq))
    fold_returns: list[float] = []
    eligible_counts: list[int] = []
    dropped_selections = 0
    start = 0
    while start + train + test <= L:
        members = set(membership_for(start + train - 1))
        train_universe: dict = {}
        for t in members:
            if t not in panel:
                continue
            sl = panel[t][start : start + train]
            if len(sl) == train and all(p is not None for p in sl):
                train_universe[t] = sl
        eligible_counts.append(len(train_universe))
        effective_top_n = max(0, min(top_n, len(train_universe)))
        ranked = rank_universe(
            train_universe, spy[start : start + train], qqq[start : start + train]
        )
        selected = [row["ticker"] for row in ranked[:effective_top_n]]
        sel_returns: list[float] = []
        test_lo, test_hi = start + train, start + train + test
        for t in selected:
            slice_t = panel[t][test_lo:test_hi]
            if delisted_in_test is not None:
                # survivorship-honest: compound a delisting haircut when the held name
                # went away inside the test window (default off -> legacy behavior).
                observed = [p for p in slice_t if p is not None]
                is_delisted = bool(delisted_in_test(t, test_lo, test_hi))
                r = delisting.adjusted_return(observed, is_delisted, delist_return)
            else:
                r = _pit_slice_return(slice_t)
            if r is None:
                dropped_selections += 1
            else:
                sel_returns.append(r)
        gross = statistics.fmean(sel_returns) if sel_returns else 0.0
        net = gross - cost_bps / 10000.0
        fold_returns.append(net)
        start += step
    summary = _summarize(fold_returns, test)
    summary["avg_eligible"] = (
        statistics.fmean([float(c) for c in eligible_counts]) if eligible_counts else 0.0
    )
    summary["dropped_selections"] = dropped_selections
    return summary


def _benchmark_walk_forward(history, train, test, step, L) -> list[float]:
    fold_returns: list[float] = []
    start = 0
    while start + train + test <= L:
        returns = [
            _slice_simple_return(history[t][start + train : start + train + test])
            for t in history
        ]
        fold_returns.append(statistics.fmean(returns) if returns else 0.0)
        start += step
    return fold_returns


def evaluate_ranking(
    history: Mapping[str, Sequence[float]],
    spy: Sequence[float],
    qqq: Sequence[float],
    top_n_values: Sequence[int] = (3, 5, 10),
    train: int = 252,
    test: int = 63,
    step: int = 63,
    cost_bps: float = 1.0,
) -> dict:
    L = min(len(c) for c in history.values()) if history else 0
    L = min(L, len(spy), len(qqq))
    out: dict = {}
    for n in top_n_values:
        out[n] = cross_sectional_walk_forward(
            history, spy, qqq, top_n=n, train=train, test=test, step=step, cost_bps=cost_bps
        )
    out["benchmark"] = _summarize(_benchmark_walk_forward(history, train, test, step, L), test)
    return out


VERDICT_T_THRESHOLD = 2.0


def _verdict(results: dict, t_threshold: float = VERDICT_T_THRESHOLD) -> str:
    strategy_keys = [k for k in results if k != "benchmark"]
    active = [k for k in strategy_keys if results[k]["fold_count"] > 0]
    if not active:
        return "No folds completed — insufficient data to assess strategy vs benchmark."
    best_n = max(active, key=lambda n: results[n]["pooled_return"])
    strat_folds = results[best_n]["fold_returns"]
    bench_folds = results["benchmark"]["fold_returns"]
    n_folds = min(len(strat_folds), len(bench_folds))
    excess = [strat_folds[i] - bench_folds[i] for i in range(n_folds)]
    if n_folds < 2:
        return (
            f"top_n={best_n} vs benchmark: only {n_folds} aligned fold(s) — "
            f"WITHIN NOISE (insufficient data; threshold={t_threshold:.2f})."
        )
    mean_excess = statistics.fmean(excess)
    sd = statistics.stdev(excess)
    if sd == 0.0:
        if mean_excess > 0.0:
            return (
                f"top_n={best_n} mean per-fold excess {mean_excess:.4f} with zero variance "
                f"(t=inf, threshold={t_threshold:.2f}) — edge EXCEEDS the noise floor."
            )
        return (
            f"top_n={best_n} mean per-fold excess {mean_excess:.4f} with zero variance "
            f"(t=0.000, threshold={t_threshold:.2f}) is WITHIN NOISE — no reliable edge."
        )
    t_stat = mean_excess / (sd / math.sqrt(n_folds))
    if abs(t_stat) < t_threshold:
        return (
            f"top_n={best_n} mean per-fold excess {mean_excess:.4f} "
            f"(t={t_stat:.3f}, threshold={t_threshold:.2f}) is WITHIN NOISE — "
            "no statistically reliable edge."
        )
    return (
        f"top_n={best_n} mean per-fold excess {mean_excess:.4f} "
        f"(t={t_stat:.3f}, threshold={t_threshold:.2f}) — edge EXCEEDS the noise floor."
    )


SURVIVORSHIP_BIAS_NOTE = (
    "Limitation: last-available adjusted close is used; true CRSP-style delisting "
    "returns are NOT separately modeled, so realized losses at the delisting event "
    "itself are not captured in the PIT figures."
)


def build_bias_comparison(survivor_results, pit_results, top_n_values) -> dict:
    """Quantify survivor-vs-PIT pooled-return inflation per top_n.

    Returns {"by_top_n": {n: {"survivor_pooled", "pit_pooled", "inflation"}}, "note": str}.
    Includes only n present in BOTH inputs; inflation == survivor_pooled - pit_pooled.
    Never raises on missing/mismatched keys (skip-and-continue).
    """
    by_top_n: dict = {}
    for n in top_n_values:
        try:
            survivor_pooled = survivor_results[n]["pooled_return"]
            pit_pooled = pit_results[n]["pooled_return"]
        except (KeyError, TypeError, IndexError):
            continue
        by_top_n[n] = {
            "survivor_pooled": survivor_pooled,
            "pit_pooled": pit_pooled,
            "inflation": survivor_pooled - pit_pooled,
        }
    return {"by_top_n": by_top_n, "note": SURVIVORSHIP_BIAS_NOTE}


def format_bias_comparison(comparison, coverage=None) -> str:
    """Deterministic text block: header, one row per compared n, note, optional coverage."""
    lines = ["Survivorship-bias comparison (survivor universe vs point-in-time)"]
    header = f"{'top_n':>6}  {'survivor':>10}  {'pit':>10}  {'inflation':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for n in sorted(comparison["by_top_n"]):
        row = comparison["by_top_n"][n]
        lines.append(
            f"{n:>6}  {row['survivor_pooled']:>10.4f}  {row['pit_pooled']:>10.4f}  "
            f"{row['inflation']:>10.4f}"
        )
    lines.append("")
    lines.append(comparison["note"])
    if coverage is not None:
        pct = coverage["coverage_pct"] * 100.0
        lines.append(
            f"PIT price coverage: {coverage['retrieved']}/{coverage['requested']} "
            f"({pct:.1f}%)"
        )
    return "\n".join(lines)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Cross-sectional rank walk-forward evaluation")
    parser.add_argument("--lookback-days", type=int, default=800)
    parser.add_argument("--train", type=int, default=252)
    parser.add_argument("--test", type=int, default=63)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--cost-bps", type=float, default=1.0)
    parser.add_argument("--pit", action="store_true", default=False)
    parser.add_argument("--top-n", action="append", default=None)
    parser.add_argument("--live", action="store_true", default=False, help="fetch live market data (network) and run the evaluation")
    args = parser.parse_args(argv)
    if args.top_n:
        flat: list[int] = []
        for val in args.top_n:
            for part in val.split(","):
                part = part.strip()
                if part:
                    flat.append(int(part))
        args.top_n = tuple(flat) if flat else (3, 5, 10)
    else:
        args.top_n = (3, 5, 10)
    return args


def main(argv=None) -> None:
    from ai_sema.market_data import get_tracked_tickers, fetch_index_history
    import pandas

    args = _parse_args(argv)
    if not args.live:
        raise SystemExit("ai_sema.rank: no live run requested; pass --live to fetch market data and run the evaluation.")
    lookback_days = args.lookback_days

    tickers = [t for t in get_tracked_tickers() if t not in ("SPY", "QQQ")]
    all_tickers = tickers + ["SPY", "QQQ"]

    series_dict = {}
    for t in all_tickers:
        series_dict[t] = fetch_index_history(t, lookback_days)

    frame = pandas.concat(series_dict.values(), axis=1, join="inner").dropna()
    frame.columns = list(series_dict.keys())

    history = {t: frame[t].tolist() for t in tickers}
    spy = frame["SPY"].tolist()
    qqq = frame["QQQ"].tolist()

    results = evaluate_ranking(
        history,
        spy,
        qqq,
        top_n_values=args.top_n,
        train=args.train,
        test=args.test,
        step=args.step,
        cost_bps=args.cost_bps,
    )

    header = f"{'top_n':>6}  {'pooled_ret':>10}  {'annualized':>10}  {'sharpe':>7}  {'worst_fold':>10}  {'folds':>5}"
    print(header)
    print("-" * len(header))
    for n in args.top_n:
        r = results[n]
        print(
            f"{n:>6}  {r['pooled_return']:>10.4f}  {r['annualized']:>10.4f}  "
            f"{r['sharpe']:>7.3f}  {r['worst_fold_return']:>10.4f}  {r['fold_count']:>5}"
        )
    b = results["benchmark"]
    print(
        f"{'B&H':>6}  {b['pooled_return']:>10.4f}  {b['annualized']:>10.4f}  "
        f"{b['sharpe']:>7.3f}  {b['worst_fold_return']:>10.4f}  {b['fold_count']:>5}"
    )
    print()
    print(_verdict(results))
    if args.pit:
        from datetime import date, timedelta

        from ai_sema import universe
        from ai_sema.universe import pit_membership, pit_price_panel

        try:
            end_date = date.today()
            start = (end_date - timedelta(days=lookback_days)).isoformat()
            end = end_date.isoformat()
            candidates = pit_membership(start) | pit_membership(end)
            panel = pit_price_panel(sorted(candidates | {"SPY", "QQQ"}), start, end)
            if not panel["dates"]:
                raise RuntimeError("empty PIT panel")
            panel_closes = panel["closes"]
            dates = panel["dates"]

            spy = universe.fetch_fund_aligned("SPY", panel["dates"])
            qqq = universe.fetch_fund_aligned("QQQ", panel["dates"])
            if all(v is None for v in spy) or all(v is None for v in qqq):
                print()
                print(
                    "PIT comparison needs SPY/QQQ from Sharadar SFP — unavailable"
                )
                return

            def _members_at(bar_index):
                return pit_membership(dates[bar_index])

            pit_results = {
                n: pit_cross_sectional_walk_forward(
                    panel_closes,
                    _members_at,
                    spy,
                    qqq,
                    top_n=n,
                    train=args.train,
                    test=args.test,
                    step=args.step,
                    cost_bps=args.cost_bps,
                )
                for n in args.top_n
            }
            print()
            print(
                format_bias_comparison(
                    build_bias_comparison(results, pit_results, args.top_n),
                    coverage=panel["coverage"],
                )
            )
        except RuntimeError:
            print()
            print(
                "PIT comparison unavailable: set SHARADAR_API_KEY and install the "
                "Nasdaq-Data-Link (nasdaqdatalink) package to enable it."
            )


if __name__ == "__main__":
    main()
