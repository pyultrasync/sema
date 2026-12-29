"""Read-only readiness check for the one stock-momentum-basket final evaluation request.

Lists every reason the experiment runner would refuse it, and whether each
month-end snapshot is as of the request's last month. Computes no result and
writes nothing.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd

from ai_sema import basket_trial, experiment_runner, holdout, month_end_returns, month_end_universe, snapshot_store
from ai_sema.experiment_registry import ExperimentRegistry, RecordError

NOT_FINAL = "not-final-request"
NOT_AT_LAST_MONTH = "snapshot-not-at-last-month"
REASONS = experiment_runner.REFUSAL_REASONS + (NOT_FINAL, NOT_AT_LAST_MONTH)
SNAPSHOT_ROLES = (
    ("universe", "universe_snapshot", month_end_universe.SNAPSHOT_SOURCE),
    ("panel", "panel_snapshot", month_end_returns.SNAPSHOT_SOURCE),
)


@dataclasses.dataclass(frozen=True)
class Readiness:
    """Outcome of one check: every refusal reason found and each snapshot's end month."""

    reasons: tuple[tuple[str, str], ...]  # (reason, detail); each reason is in REASONS
    snapshot_ends: tuple[tuple[str, str, bool], ...]  # (role, name, ends in the last month)
    last_month: str  # "" when the request was not read

    @property
    def ready(self) -> bool:
        return not self.reasons


def _as_of_month(name: str) -> str:
    # The as_of segment of a snapshot name is its end; a name that is not three parts never matches.
    parts = name.split(snapshot_store.NAME_SEPARATOR)
    return parts[1][:7] if len(parts) == 3 else ""


def _end_reasons(req: dict) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str]]]:
    month = req["end"][:7]
    ends: list[tuple[str, str, bool]] = []
    reasons: list[tuple[str, str]] = []
    for role, key, _source in SNAPSHOT_ROLES:
        name = req[key]
        as_of = _as_of_month(name)
        ok = as_of == month
        ends.append((role, name, ok))
        if not ok:
            reasons.append(
                (NOT_AT_LAST_MONTH, f"{role} snapshot {name} is as of {as_of or 'an unreadable date'}, request ends in {month}")
            )
    return ends, reasons


def render(result: Readiness) -> list[str]:
    lines = [
        f"{role} snapshot {name}: ends in {result.last_month}: {'yes' if ok else 'no'}"
        for role, name, ok in result.snapshot_ends
    ]
    lines.extend(f"not ready: {reason}: {detail}" for reason, detail in result.reasons)
    lines.append("ready" if result.ready else "not ready")
    return lines


def _holdout_reasons(req: dict, policy_path: Path) -> list[tuple[str, str]]:
    # HoldoutPolicyError propagates: the runner does not turn it into a refusal either.
    policy = holdout.load_holdout_policy(policy_path)
    reasons: list[tuple[str, str]] = []
    try:
        experiment_runner._final_period(policy, req["start"], req["end"])
    except experiment_runner.RequestRefused as exc:
        reasons.append((exc.reason, exc.detail))
    if isinstance(policy, holdout.HoldoutPolicy):
        others = holdout.HoldoutPolicy(
            policy.period_start,
            policy.period_end,
            policy.held_out_tickers,
            tuple(p for p in policy.periods if p.hypothesis != experiment_runner.BASKET_KIND),
        )
        first, last = basket_trial.data_window(req["start"], req["end"])
        check = holdout.check_crossing(others, first, last, [])
        if check.crosses:
            reasons.append(("holdout-crossing", "; ".join(check.reasons)))
    return reasons


def _registry_reasons(reg: ExperimentRegistry) -> list[tuple[str, str]]:
    try:
        existing = experiment_runner._recorded_final(reg)
    except RecordError as exc:
        return [("registry-refused", str(exc))]
    if existing is None:
        return []
    return [
        (
            "registry-refused",
            f"final evaluation for {experiment_runner.BASKET_KIND} already recorded at {existing['recorded_at']} "
            f"against holdout {existing['holdout_id']}",
        )
    ]


def _snapshot_reasons(req: dict, root: Path) -> list[tuple[str, str]]:
    # Same conditions and detail text as the runner's _run_basket, but every failure is collected.
    start, end = req["start"], req["end"]
    universe_name, panel_name = req["universe_snapshot"], req["panel_snapshot"]
    reasons: list[tuple[str, str]] = []
    held = snapshot_store.list_snapshots(root)
    frames = {}
    for role, key, source in SNAPSHOT_ROLES:
        name = req[key]
        if name not in held or name.split(snapshot_store.NAME_SEPARATOR)[0] != source:
            reasons.append(("snapshot-missing", f"no {source} snapshot named {name!r} under {root}"))
        else:
            frames[role] = snapshot_store.load_snapshot(name, root)

    if "universe" in frames:
        universe = frames["universe"]
        if not isinstance(universe, pd.DataFrame) or any(c not in universe.columns for c in basket_trial.UNIVERSE_COLUMNS):
            reasons.append(("snapshot-lacks-data", f"snapshot {universe_name} is not a month-end universe"))
            del frames["universe"]
    if "panel" in frames:
        panel = frames["panel"]
        if not isinstance(panel, pd.DataFrame) or panel.columns.nlevels != 3:
            reasons.append(("snapshot-lacks-data", f"snapshot {panel_name} is not a month-end return panel"))
            del frames["panel"]

    months = basket_trial.realised_months(start, end)
    if "universe" in frames and "panel" in frames:
        missing = basket_trial.missing_months(frames["universe"], frames["panel"], months)
        if missing:
            reasons.append(
                (
                    "snapshot-lacks-data",
                    f"snapshots {universe_name} and {panel_name} lack months {', '.join(missing)} for {start}..{end}",
                )
            )
    if "panel" in frames:
        missing_proxy = basket_trial.missing_proxy_months(frames["panel"], months)
        if missing_proxy:
            reasons.append(
                (
                    "snapshot-lacks-data",
                    f"snapshot {panel_name} lacks index proxy returns for months {', '.join(missing_proxy)}",
                )
            )
    if "universe" in frames and basket_trial.parse_config(req["config"]).min_dollar_volume is not None:
        missing_volume = basket_trial.missing_dollar_volume(frames["universe"], months)
        if missing_volume:
            reasons.append(
                (
                    "snapshot-lacks-data",
                    f"snapshot {universe_name} lacks dollar volume for formation months {', '.join(missing_volume)}",
                )
            )
    return reasons


def check(
    request_path: Path,
    *,
    snapshot_root: Path = snapshot_store.DEFAULT_ROOT,
    registry: ExperimentRegistry | None = None,
    holdout_policy_path: Path = holdout.DEFAULT_POLICY_PATH,
) -> Readiness:
    """List every reason the runner would refuse this final request; HoldoutPolicyError propagates."""
    try:
        req = experiment_runner._read_request(Path(request_path))
    except experiment_runner.RequestRefused as exc:
        # A malformed request has no interpretable field, so no later check can run.
        return Readiness(((exc.reason, exc.detail),), (), "")
    not_final = f"request is not a {experiment_runner.BASKET_KIND} final evaluation request"
    if req["kind"] != experiment_runner.BASKET_KIND:
        reasons = []
        if req["kind"] != experiment_runner.TREND_KIND:
            reasons.append(("kind-not-allowed", f"kind {req['kind']!r} is not {experiment_runner.TREND_KIND!r}"))
        reasons.append((NOT_FINAL, not_final))
        return Readiness(tuple(reasons), (), "")
    if experiment_runner.FINAL_KEY not in req:
        return Readiness(((NOT_FINAL, not_final),), (), "")
    reg = ExperimentRegistry() if registry is None else registry
    ends, end_reasons = _end_reasons(req)
    reasons = (
        _holdout_reasons(req, holdout_policy_path)
        + _registry_reasons(reg)
        + _snapshot_reasons(req, snapshot_root)
        + end_reasons
    )
    return Readiness(tuple(reasons), tuple(ends), req["end"][:7])
