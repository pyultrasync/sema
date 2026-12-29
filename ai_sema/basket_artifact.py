"""EXPERIMENTAL / UNVALIDATED: daily writer of today's stock basket artifact.

Needs no setting and is safe to call every day. Reads only held snapshots and the experiment
registry, fetches nothing, places no orders and writes nothing to the registry. The month built is
the newest return panel's month, and only today's or the previous calendar month is written: the
reservation refusal in stock_momentum_basket.load_and_build is skipped for those two months and any
other month is refused. A refusal prints one line, exits 1 and leaves the stored file as it was.

Usage: python -m ai_sema.basket_artifact
"""

import datetime
import json
import os
import sys
from pathlib import Path

from ai_sema import basket_trial, holdout, month_end_returns, snapshot_store
from ai_sema import stock_momentum_basket as smb
from ai_sema.experiment_registry import ExperimentRegistry, RecordError

FORMAT_VERSION = 1
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "state" / "artifacts" / "stock-basket.json"
USAGE = "usage: python -m ai_sema.basket_artifact"
REFUSAL_REASONS = ("no-snapshot", "basket-refused", "registry-error", "old-month")


class ArtifactRefused(Exception):
    """An artifact write was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _live_months(today: datetime.date) -> tuple[str, str]:
    """Today's and the previous calendar month, as YYYY-MM labels."""
    previous = today.replace(day=1) - datetime.timedelta(days=1)
    return (today.strftime("%Y-%m"), previous.strftime("%Y-%m"))


def _holdings(basket: smb.Basket) -> list[dict]:
    return [{"ticker": t, "sector": s, "weight": w} for t, s, w in basket.holdings]


def _latest_experiment(registry_path) -> dict:
    """The last registry record for the basket hypothesis, in file order."""
    try:
        records = ExperimentRegistry(registry_path).records()
    except RecordError as exc:
        raise ArtifactRefused("registry-error", str(exc)) from exc
    matches = [r for r in records if r.hypothesis_id == smb.HYPOTHESIS]
    if not matches:
        return {
            "status": "none",
            "label": smb.LABEL,
            "reason": f"no {smb.HYPOTHESIS} record in {registry_path}",
        }
    r = matches[-1]
    return {
        "status": "recorded",
        "label": smb.LABEL,
        "record_id": r.record_id,
        "verdict": r.verdict,
        "data_snapshot_id": r.data_snapshot_id,
        "metrics": dict(r.metrics),
    }


def _benchmark_lines(experiment: dict) -> list[str]:
    metrics = experiment.get("metrics", {})
    if "benchmark_returns" in metrics and "excess_vs_equal_weight" in metrics:
        returns = metrics["benchmark_returns"]
        return [
            (
                f"equal-weight benchmark compounded return {basket_trial.compounded_return(returns):.6f} "
                f"over {len(returns)} months ({smb.LABEL})"
            ),
            f"excess vs equal weight {float(metrics['excess_vs_equal_weight']):.6f} ({smb.LABEL})",
        ]
    return [f"no benchmark recorded for {smb.HYPOTHESIS}"]


def build_artifact(*, root, registry_path, policy_path, today: datetime.date) -> dict:
    """Build the artifact from the newest return panel's month; refusals are ArtifactRefused."""
    panel_name = month_end_returns._newest(month_end_returns.SNAPSHOT_SOURCE, root)
    if panel_name is None:
        raise ArtifactRefused(
            "no-snapshot",
            f"no {month_end_returns.SNAPSHOT_SOURCE} snapshot under {root}; "
            "run universe-snapshot, then return-panel, first",
        )
    snapshot_month = panel_name.split(snapshot_store.NAME_SEPARATOR)[1][:7]
    config = smb.BasketConfig()
    live = snapshot_month in _live_months(today)
    try:
        result = smb.load_and_build(
            snapshot_month, config, root=root, policy_path=policy_path, holdout_exempt=live
        )
    except smb.BasketRefused as exc:
        raise ArtifactRefused("basket-refused", str(exc)) from exc
    if not live:
        raise ArtifactRefused(
            "old-month",
            f"{snapshot_month} is not the current or previous month ({', '.join(_live_months(today))})",
        )
    baseline_names = len(result.baseline.holdings)
    complete = baseline_names >= smb.MIN_BASELINE_NAMES
    experiment = _latest_experiment(registry_path)
    return {
        "format_version": FORMAT_VERSION,
        "date": today.isoformat(),
        "snapshot_month": snapshot_month,
        "panel_snapshot": panel_name,
        "label": smb.LABEL,
        "regime": {"state": result.gate_state, "rule": f"{smb.INDEX_COLUMN[2]} vs its 12-month mean"},
        "gated": {
            "top_n": config.top_n,
            "holdings": _holdings(result.gated),
            "cash": result.gated.cash,
        },
        "baseline": {
            "min_names": smb.MIN_BASELINE_NAMES,
            "holdings": _holdings(result.baseline),
            "cash": result.baseline.cash,
            "complete": complete,
            "reason": None if complete else (
                f"only {baseline_names} eligible names; at least {smb.MIN_BASELINE_NAMES} required"
            ),
        },
        "excluded": [[t, r] for t, r in result.excluded],
        "experiment": experiment,
        "benchmark_lines": _benchmark_lines(experiment),
    }


def write_artifact(artifact: dict, path: Path) -> Path:
    """Write via a temp file in the same directory, then os.replace, so no half-written file remains."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(artifact, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def main(
    argv=None,
    *,
    root: Path = snapshot_store.DEFAULT_ROOT,
    registry_path: str | None = None,
    policy_path: Path = holdout.DEFAULT_POLICY_PATH,
    path: Path = DEFAULT_PATH,
    today: datetime.date | None = None,
) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        artifact = build_artifact(
            root=root,
            registry_path=registry_path,
            policy_path=policy_path,
            today=today or datetime.date.today(),
        )
    except ArtifactRefused as exc:
        print("basket-artifact: " + " ".join(str(exc).split()), file=sys.stderr)
        return 1
    written = write_artifact(artifact, path)
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
