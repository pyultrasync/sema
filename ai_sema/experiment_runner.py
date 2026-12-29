"""Headless experiment runner: one request file in, one registry record out.

Runs the validated
trend backtest, or a stock-momentum-basket development trial, against locally
held snapshots, after the holdout check, and writes exactly one record through
the experiment registry. It never
fetches data, never sends a message and never touches the paper or basket
ledgers.

Usage: python -m ai_sema.experiment_runner <request_file>
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

from ai_sema import basket_trial, holdout, month_end_returns, month_end_universe, snapshot_store, tsmom, tsmom_backtest
from ai_sema.experiment_registry import FORMAT_VERSION, ExperimentRegistry, RecordError, canonical_digest

TREND_KIND = "tsmom-backtest"
REQUEST_KEYS = frozenset({"kind", "snapshot", "start", "end"})
BASKET_KIND = basket_trial.KIND
BASKET_REQUEST_KEYS = frozenset({"kind", "universe_snapshot", "panel_snapshot", "start", "end", "config", "trials"})
BASKET_STRING_KEYS = ("end", "kind", "panel_snapshot", "start", "universe_snapshot")
FINAL_KEY = "final"
FINAL_LIMIT_KEY = "max_drawdown_limit"
FINAL_REQUEST_KEYS = BASKET_REQUEST_KEYS | {FINAL_KEY}
BASKET_KEY_SETS = (BASKET_REQUEST_KEYS, FINAL_REQUEST_KEYS, FINAL_REQUEST_KEYS | {FINAL_LIMIT_KEY})
RECORD_VERDICT = "unreviewed"
REFUSAL_REASONS = (
    "request-malformed",
    "kind-not-allowed",
    "holdout-crossing",
    "snapshot-missing",
    "snapshot-lacks-data",
    "registry-refused",
)
USAGE = "usage: python -m ai_sema.experiment_runner <request_file>"
_REPO_ROOT = Path(__file__).resolve().parent.parent


class RequestRefused(Exception):
    """A request was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _strict_date(value) -> datetime.date | None:
    """The date for an exact ``YYYY-MM-DD`` string, else None."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def _read_request(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RequestRefused("request-malformed", f"cannot read {path}: {exc}")
    if not isinstance(data, dict):
        raise RequestRefused("request-malformed", "request must be a JSON object")
    if data.get("kind") == BASKET_KIND:
        return _read_basket_request(data)
    if set(data) != REQUEST_KEYS:
        raise RequestRefused(
            "request-malformed", f"request keys must be exactly {sorted(REQUEST_KEYS)}, got {sorted(data)}"
        )
    for key in sorted(REQUEST_KEYS):
        if not isinstance(data[key], str) or data[key] == "":
            raise RequestRefused("request-malformed", f"field {key} must be a non-empty string")
    start, end = _strict_date(data["start"]), _strict_date(data["end"])
    if start is None or end is None:
        raise RequestRefused("request-malformed", "start and end must be YYYY-MM-DD dates")
    if start > end:
        raise RequestRefused("request-malformed", f"start {data['start']} is after end {data['end']}")
    return data


def _read_basket_request(data: dict) -> dict:
    if set(data) not in BASKET_KEY_SETS:
        raise RequestRefused(
            "request-malformed",
            f"request keys must be exactly one of {[sorted(s) for s in BASKET_KEY_SETS]}, got {sorted(data)}",
        )
    for key in BASKET_STRING_KEYS:
        if not isinstance(data[key], str) or data[key] == "":
            raise RequestRefused("request-malformed", f"field {key} must be a non-empty string")
    start, end = _strict_date(data["start"]), _strict_date(data["end"])
    if start is None or end is None:
        raise RequestRefused("request-malformed", "start and end must be YYYY-MM-DD dates")
    if start > end:
        raise RequestRefused("request-malformed", f"start {data['start']} is after end {data['end']}")
    if type(data["trials"]) is not int or data["trials"] < 1:
        raise RequestRefused("request-malformed", f"trials must be an integer >= 1, got {data['trials']!r}")
    try:
        basket_trial.parse_config(data["config"])
    except ValueError as exc:
        raise RequestRefused("request-malformed", f"config: {exc}")
    if FINAL_KEY in data and data[FINAL_KEY] is not True:
        raise RequestRefused("request-malformed", f"field {FINAL_KEY} must be true, got {data[FINAL_KEY]!r}")
    if FINAL_LIMIT_KEY in data:
        limit = data[FINAL_LIMIT_KEY]
        if type(limit) not in (int, float) or not 0 < limit <= 1:
            raise RequestRefused("request-malformed", f"{FINAL_LIMIT_KEY} must be a number in (0, 1], got {limit!r}")
    return data


def _final_period(policy, start: str, end: str) -> holdout.ReservedPeriod:
    """The one reserved period scoped to the basket hypothesis; a final window must equal it exactly."""
    periods = () if isinstance(policy, holdout.NoHoldoutPolicy) else tuple(
        p for p in policy.periods if p.hypothesis == BASKET_KIND
    )
    if len(periods) != 1:
        raise RequestRefused(
            "kind-not-allowed",
            f"final evaluation needs exactly one reserved period for hypothesis {BASKET_KIND}, found {len(periods)}",
        )
    period = periods[0]
    if (start, end) != (period.start.isoformat(), period.end.isoformat()):
        raise RequestRefused(
            "holdout-crossing",
            f"final evaluation must cover exactly reserved period {period.name} "
            f"{period.start.isoformat()}..{period.end.isoformat()}, got {start}..{end}",
        )
    return period


def _recorded_final(reg: ExperimentRegistry) -> dict | None:
    """The recorded final evaluation of a basket-hypothesis experiment, else None."""
    hypotheses = {r.record_id: r.hypothesis_id for r in reg.records()}
    for entry in reg.final_evaluations():
        if hypotheses.get(entry["experiment_id"]) == BASKET_KIND:
            return entry
    return None


def _run_basket(
    req: dict,
    *,
    snapshot_root: Path,
    registry: ExperimentRegistry | None,
    holdout_policy_path: Path,
    commit_reader: Callable[[], str] | None,
) -> str:
    config = basket_trial.parse_config(req["config"])
    start, end = req["start"], req["end"]
    universe_name, panel_name = req["universe_snapshot"], req["panel_snapshot"]
    final = FINAL_KEY in req
    reg = ExperimentRegistry() if registry is None else registry

    first, last = basket_trial.data_window(start, end)
    policy = holdout.load_holdout_policy(holdout_policy_path)
    if final:
        period = _final_period(policy, start, end)
        others = holdout.HoldoutPolicy(
            policy.period_start,
            policy.period_end,
            policy.held_out_tickers,
            tuple(p for p in policy.periods if p.hypothesis != BASKET_KIND),
        )
        check = holdout.check_crossing(others, first, last, [])
    else:
        check = holdout.check_crossing(policy, first, last, [], hypothesis=BASKET_KIND)
    if check.crosses:
        raise RequestRefused("holdout-crossing", "; ".join(check.reasons))
    if final:
        existing = _recorded_final(reg)
        if existing is not None:
            raise RequestRefused(
                "registry-refused",
                f"final evaluation for {BASKET_KIND} already recorded at {existing['recorded_at']} "
                f"against holdout {existing['holdout_id']}",
            )

    held = snapshot_store.list_snapshots(snapshot_root)
    for name, source in (
        (universe_name, month_end_universe.SNAPSHOT_SOURCE),
        (panel_name, month_end_returns.SNAPSHOT_SOURCE),
    ):
        if name not in held or name.split(snapshot_store.NAME_SEPARATOR)[0] != source:
            raise RequestRefused("snapshot-missing", f"no {source} snapshot named {name!r} under {snapshot_root}")
    universe = snapshot_store.load_snapshot(universe_name, snapshot_root)
    panel = snapshot_store.load_snapshot(panel_name, snapshot_root)

    months = basket_trial.realised_months(start, end)
    if not isinstance(universe, pd.DataFrame) or any(c not in universe.columns for c in basket_trial.UNIVERSE_COLUMNS):
        raise RequestRefused("snapshot-lacks-data", f"snapshot {universe_name} is not a month-end universe")
    if not isinstance(panel, pd.DataFrame) or panel.columns.nlevels != 3:
        raise RequestRefused("snapshot-lacks-data", f"snapshot {panel_name} is not a month-end return panel")
    missing = basket_trial.missing_months(universe, panel, months)
    if missing:
        raise RequestRefused(
            "snapshot-lacks-data",
            f"snapshots {universe_name} and {panel_name} lack months {', '.join(missing)} for {start}..{end}",
        )

    missing_proxy = basket_trial.missing_proxy_months(panel, months)
    if missing_proxy:
        raise RequestRefused(
            "snapshot-lacks-data",
            f"snapshot {panel_name} lacks index proxy returns for months {', '.join(missing_proxy)}",
        )
    if config.min_dollar_volume is not None:
        missing_volume = basket_trial.missing_dollar_volume(universe, months)
        if missing_volume:
            raise RequestRefused(
                "snapshot-lacks-data",
                f"snapshot {universe_name} lacks dollar volume for formation months {', '.join(missing_volume)}",
            )
    steps = basket_trial.walk_forward(universe, panel, months, config)
    digest = {"kind": BASKET_KIND, "start": start, "end": end, "config": basket_trial.digest_config(req["config"]), "trials": req["trials"]}
    verdict = RECORD_VERDICT
    if final:
        limit = float(req.get(FINAL_LIMIT_KEY, basket_trial.DEFAULT_DRAWDOWN_LIMIT))
        result = basket_trial.final_verdict(steps, limit)
        digest.update({FINAL_KEY: True, FINAL_LIMIT_KEY: limit})
        verdict = result["verdict"]
    record = {
        "hypothesis_id": BASKET_KIND,
        "config_digest": canonical_digest(digest),
        "data_snapshot_id": f"{universe_name}+{panel_name}",
        "repository_commit": (commit_reader or _git_commit)(),
        "metrics": basket_trial.trial_metrics(steps, req["trials"]),
        "verdict": verdict,
        "format_version": FORMAT_VERSION,
    }
    try:
        record_id = reg.append(record)
        if final:
            reg.record_final_evaluation(record_id, period.name, result, verdict)
    except RecordError as exc:
        raise RequestRefused("registry-refused", str(exc))
    return record_id


def run_request(
    request_path: Path,
    *,
    snapshot_root: Path = snapshot_store.DEFAULT_ROOT,
    registry: ExperimentRegistry | None = None,
    holdout_policy_path: Path = holdout.DEFAULT_POLICY_PATH,
    commit_reader: Callable[[], str] | None = None,
) -> str:
    """Run one request and return the new record id; raise RequestRefused on any refusal."""
    req = _read_request(Path(request_path))
    if req["kind"] == BASKET_KIND:
        return _run_basket(
            req,
            snapshot_root=snapshot_root,
            registry=registry,
            holdout_policy_path=holdout_policy_path,
            commit_reader=commit_reader,
        )
    if req["kind"] != TREND_KIND:
        raise RequestRefused("kind-not-allowed", f"kind {req['kind']!r} is not {TREND_KIND!r}")
    start, end, name = req["start"], req["end"], req["snapshot"]

    check = holdout.check_crossing(
        holdout.load_holdout_policy(holdout_policy_path),
        _strict_date(start),
        _strict_date(end),
        tsmom.TSMOM_ETFS,
        hypothesis=TREND_KIND,
    )
    if check.crosses:
        raise RequestRefused("holdout-crossing", "; ".join(check.reasons))

    if name not in snapshot_store.list_snapshots(snapshot_root):
        raise RequestRefused("snapshot-missing", f"no snapshot named {name!r} under {snapshot_root}")
    frame = snapshot_store.load_snapshot(name, snapshot_root)

    if (
        not isinstance(frame, pd.DataFrame)
        or any(etf not in frame.columns for etf in tsmom.TSMOM_ETFS)
        or start[:7] not in frame.index
        or end[:7] not in frame.index
    ):
        raise RequestRefused("snapshot-lacks-data", f"snapshot {name} does not cover {start}..{end}")
    keys = [k for k in frame.index if start[:7] <= k <= end[:7]]
    window = frame.loc[keys, list(tsmom.TSMOM_ETFS)]
    if window.isna().any().any():
        raise RequestRefused("snapshot-lacks-data", f"snapshot {name} has gaps in {start}..{end}")

    panel = {etf: [float(v) for v in window[etf]] for etf in tsmom.TSMOM_ETFS}
    stats = tsmom_backtest.backtest_stats(panel)

    record = {
        "hypothesis_id": TREND_KIND,
        "config_digest": canonical_digest(
            {"kind": TREND_KIND, "start": start, "end": end, "etfs": list(tsmom.TSMOM_ETFS)}
        ),
        "data_snapshot_id": name,
        "repository_commit": (commit_reader or _git_commit)(),
        "metrics": stats,
        "verdict": RECORD_VERDICT,
        "format_version": FORMAT_VERSION,
    }
    try:
        return (ExperimentRegistry() if registry is None else registry).append(record)
    except RecordError as exc:
        raise RequestRefused("registry-refused", str(exc))


def main(
    argv=None,
    *,
    snapshot_root: Path = snapshot_store.DEFAULT_ROOT,
    registry: ExperimentRegistry | None = None,
    holdout_policy_path: Path = holdout.DEFAULT_POLICY_PATH,
    commit_reader: Callable[[], str] | None = None,
) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print(USAGE)
        return 0
    if len(args) > 1:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        record_id = run_request(
            Path(args[0]),
            snapshot_root=snapshot_root,
            registry=registry,
            holdout_policy_path=holdout_policy_path,
            commit_reader=commit_reader,
        )
    except RequestRefused as exc:
        print(f"refused: {exc.reason}: {exc.detail}", file=sys.stderr)
        return 1
    print(f"recorded {record_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
