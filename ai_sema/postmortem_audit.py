"""Read-only post-mortem audit of a recorded stock-momentum-basket run.

Research only. Reports counts and percentages only: revised-ticker exposure,
delisting-haircut counts and drifted turnover with its cost. It writes nothing:
no registry line, record, verdict, snapshot or lock file.

The question file must be registered before the audit runs. The owner runs:

    ExperimentRegistry(path).append({"hypothesis_id": "postmortem-audit-questions",
        "config_digest": canonical_digest(question), ...other ExperimentRecord fields...})

The audit matches on hypothesis_id and config_digest only, and refuses before
computing anything when no such record exists.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from ai_sema import basket_trial, experiment_runner, final_readiness, holdout, month_end_returns, snapshot_store
from ai_sema.experiment_registry import ExperimentRegistry, RecordError, canonical_digest

NAME = "postmortem-audit"
QUESTION_HYPOTHESIS = "postmortem-audit-questions"
REFUSAL_REASONS = (
    "question-unparseable",
    "registry-unreadable",
    "question-unregistered",
    "question-hash-mismatch",
    "holdout-policy-unreadable",
    "request-malformed",
    "tickers-unreadable",
    "holdout-crossing",
    "snapshot-missing",
    "snapshot-lacks-data",
)
HAIRCUT_CASES = ("replaced-observed", "no-observed-return")
TURNOVER_LABEL = "sum of |target weight - prior weight| per rebalance, as recorded"


class AuditRefused(Exception):
    """The audit was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def question_digest(path) -> str:
    """The canonical digest of the question file, which must hold one JSON object."""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditRefused("question-unparseable", f"cannot read {path}: {exc}")
    if not isinstance(obj, dict):
        raise AuditRefused("question-unparseable", f"{path} must hold a JSON object")
    return canonical_digest(obj)


def check_registration(digest: str, registry: ExperimentRegistry) -> None:
    """Refuse unless a record with the question hypothesis and this digest is in the registry."""
    try:
        records = registry.records()
    except RecordError as exc:
        raise AuditRefused("registry-unreadable", str(exc))
    matches = [r for r in records if r.hypothesis_id == QUESTION_HYPOTHESIS]
    if not matches:
        raise AuditRefused("question-unregistered", f"no {QUESTION_HYPOTHESIS} record in {registry.path}")
    if digest not in {r.config_digest for r in matches}:
        raise AuditRefused(
            "question-hash-mismatch", f"question file digest {digest} matches no {QUESTION_HYPOTHESIS} record"
        )


def read_tickers(path) -> frozenset[str]:
    """The revised tickers, one per line, as exact strings."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise AuditRefused("tickers-unreadable", f"cannot read {path}: {exc}")
    tickers = frozenset(line.strip() for line in text.splitlines() if line.strip())
    if not tickers:
        raise AuditRefused("tickers-unreadable", f"{path} lists no ticker")
    return tickers


def check_holdout(req: dict, policy_path, registry: ExperimentRegistry) -> None:
    """Refuse a window in another reserved period, or in the basket's own before its final evaluation is recorded."""
    try:
        policy = holdout.load_holdout_policy(Path(policy_path))
    except holdout.HoldoutPolicyError as exc:
        raise AuditRefused("holdout-policy-unreadable", str(exc))
    first, last = basket_trial.data_window(req["start"], req["end"])
    if isinstance(policy, holdout.HoldoutPolicy):
        others = holdout.HoldoutPolicy(
            policy.period_start,
            policy.period_end,
            policy.held_out_tickers,
            tuple(p for p in policy.periods if p.hypothesis != experiment_runner.BASKET_KIND),
        )
        check = holdout.check_crossing(others, first, last, [])
        if check.crosses:
            raise AuditRefused("holdout-crossing", "; ".join(check.reasons))
    check = holdout.check_crossing(policy, first, last, [], hypothesis=experiment_runner.BASKET_KIND)
    if not check.crosses:
        return
    try:
        recorded = experiment_runner._recorded_final(registry)
    except RecordError as exc:
        raise AuditRefused("registry-unreadable", str(exc))
    if recorded is None:
        raise AuditRefused(
            "holdout-crossing",
            "; ".join(check.reasons) + "; the reserved window stays unseen until its final evaluation is recorded",
        )


def load_frames(req: dict, root) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The universe and panel named in the request, refused under the runner's own snapshot conditions."""
    reasons = final_readiness._snapshot_reasons(req, Path(root))
    if reasons:
        raise AuditRefused(reasons[0][0], reasons[0][1])
    return (
        snapshot_store.load_snapshot(req["universe_snapshot"], Path(root)),
        snapshot_store.load_snapshot(req["panel_snapshot"], Path(root)),
    )


def haircut_case(panel: pd.DataFrame, month: str, ticker: str) -> str | None:
    """Which haircut path basket_trial._holding_return takes for this holding; None when it uses the observed return."""
    del_key = ("delisted", month_end_returns.STOCK_ROLE, ticker)
    ret_key = ("return", month_end_returns.STOCK_ROLE, ticker)
    delisted = del_key in panel.columns and pd.notna(panel.loc[month, del_key]) and bool(panel.loc[month, del_key])
    observed = ret_key in panel.columns and pd.notna(panel.loc[month, ret_key])
    if observed:
        return HAIRCUT_CASES[0] if delisted else None
    return HAIRCUT_CASES[1]


def exposure(steps, tickers) -> tuple[int, int, float]:
    """(revised position-periods, all position-periods, revised share of summed weight in percent)."""
    held = [(t, w) for s in steps for t, w in s.weights]
    revised = [w for t, w in held if t in tickers]
    total = math.fsum(w for _, w in held)
    return len(revised), len(held), 100 * math.fsum(revised) / total if total else 0.0


def _case_counts(pairs, panel: pd.DataFrame) -> dict[str, int]:
    cases = [haircut_case(panel, month, t) for month, t in pairs]
    return {"positions": len(cases), **{case: cases.count(case) for case in HAIRCUT_CASES}}


def haircut_counts(steps, panel: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Haircut-path counts over the strategy's holdings and over the benchmark's names."""
    return {
        "strategy": _case_counts([(s.month, t) for s in steps for t, _ in s.weights], panel),
        "benchmark": _case_counts([(s.month, t) for s in steps for t in s.benchmark_names], panel),
    }


def drifted_weights(weights: dict, panel: pd.DataFrame, month: str, haircut: float, budget: float) -> dict:
    """The weights after one month's holding returns, haircut included; cash earns 0. Empty when nothing is left."""
    returns = {t: basket_trial._holding_return(panel, month, t, haircut) for t in sorted(weights)}
    growth = budget + math.fsum(weights[t] * returns[t] for t in sorted(weights))
    if growth <= 0:
        return {}
    return {t: budget * weights[t] * (1 + returns[t]) / growth for t in sorted(weights)}


def drift_turnover(steps, panel: pd.DataFrame, haircut: float, budget: float) -> list[float]:
    """Per-month turnover against the drifted prior book: the recorded sum of absolute differences, not halved."""
    out: list[float] = []
    for i, step in enumerate(steps):
        target = dict(step.weights)
        prior = {} if i == 0 else drifted_weights(dict(steps[i - 1].weights), panel, steps[i - 1].month, haircut, budget)
        out.append(float(sum(abs(target.get(t, 0.0) - prior.get(t, 0.0)) for t in sorted(set(target) | set(prior)))))
    return out


def _pct(count: float, total: float) -> float:
    return 100 * count / total if total else 0.0


def _haircut_line(label: str, counts: dict[str, int]) -> str:
    n = counts["positions"]
    replaced, absent = (counts[case] for case in HAIRCUT_CASES)
    return (
        f"delisting haircut, {label}: replaced an observed last-month return {replaced}/{n} ({_pct(replaced, n):.2f}%); "
        f"no observed return {absent}/{n} ({_pct(absent, n):.2f}%)"
    )


def render(months: int, exposure_figures, haircuts: dict, recorded: list[float], drifted: list[float], cost_bps: float) -> list[str]:
    """The report lines: counts and percentages only."""
    revised, positions, share = exposure_figures
    as_recorded, as_drifted = (_pct(math.fsum(values), len(values)) for values in (recorded, drifted))
    return [
        f"{NAME}: counts and percentages only",
        f"months: {months}",
        f"revised-ticker exposure: position-periods {revised}/{positions} ({_pct(revised, positions):.2f}%); weight share {share:.2f}%",
        _haircut_line("strategy", haircuts["strategy"]),
        _haircut_line("benchmark", haircuts["benchmark"]),
        f"turnover ({TURNOVER_LABEL}): as recorded mean {as_recorded:.2f}% per month; drifted mean {as_drifted:.2f}% per month",
        f"cost at {cost_bps:g} bps of turnover: as recorded mean {as_recorded * cost_bps / 10_000:.4f}% per month; "
        f"drifted mean {as_drifted * cost_bps / 10_000:.4f}% per month",
    ]


def audit(question_path, request_path, tickers_path, *, snapshot_root, registry: ExperimentRegistry, holdout_policy_path) -> list[str]:
    """Run the audit and return its report lines; raise AuditRefused, before computing anything, on any refusal."""
    check_registration(question_digest(question_path), registry)
    try:
        req = experiment_runner._read_request(Path(request_path))
    except experiment_runner.RequestRefused as exc:
        raise AuditRefused("request-malformed", exc.detail)
    except UnicodeDecodeError as exc:
        raise AuditRefused("request-malformed", f"cannot read {request_path}: {exc}")
    if req["kind"] != experiment_runner.BASKET_KIND:
        raise AuditRefused("request-malformed", f"request kind {req['kind']!r} is not {experiment_runner.BASKET_KIND!r}")
    tickers = read_tickers(tickers_path)
    check_holdout(req, holdout_policy_path, registry)
    universe, panel = load_frames(req, snapshot_root)

    config = basket_trial.parse_config(req["config"])
    months = basket_trial.realised_months(req["start"], req["end"])
    steps = basket_trial.walk_forward(universe, panel, months, config)
    recorded = [float(s.turnover) for s in steps]
    drifted = drift_turnover(steps, panel, config.delisting_haircut, config.basket.budget)
    return render(len(steps), exposure(steps, tickers), haircut_counts(steps, panel), recorded, drifted, config.cost_bps)
