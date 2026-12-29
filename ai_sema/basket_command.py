"""EXPERIMENTAL / UNVALIDATED: render the stored daily stock-basket artifact for the bot and record it in the tracker.

Reads only the artifact JSON written by ai_sema.basket_artifact and the tracker ledger;
fetches nothing, rebuilds nothing and places no orders. A missing or stale artifact is
reported as such and nothing is shown as current or recorded.
"""

import datetime
import json
import logging
from pathlib import Path

from ai_sema import basket_artifact, month_end_returns, tracker
from ai_sema import stock_momentum_basket as smb
from ai_sema.advice_line import end_with_not_advice
from ai_sema.owner_value_contract import result_line

COMMAND = "stock-basket"
TRACK_KIND = "stock-basket"
MAX_AGE_DAYS = 1
NOTIONAL_BUDGET = 10000.0
RISK_LINE = (
    "Risk: concentrated single-stock basket, monthly hold, no fees modelled; "
    "HIGH RISK, size to your own risk."
)
STALE_PREFIX = "No current stock basket is available yet."

logger = logging.getLogger(__name__)


def load_artifact(path: Path) -> dict | None:
    """The stored artifact, or None when the file is missing, unreadable, unparseable or not an object."""
    if not path.exists():
        return None
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(artifact, dict):
        return None
    return artifact


def _prepared_date(artifact: dict) -> datetime.date | None:
    """The artifact's date field as a date; None when absent, not a string or not ISO."""
    raw = artifact.get("date")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.date.fromisoformat(raw)
    except ValueError:
        return None


def artifact_age_days(artifact: dict, today: datetime.date) -> int | None:
    """Days between the artifact's date and today; None for an unknown format or bad date."""
    if artifact.get("format_version") != basket_artifact.FORMAT_VERSION:
        return None
    date = _prepared_date(artifact)
    if date is None:
        return None
    return (today - date).days


def is_fresh(artifact: dict, today: datetime.date) -> bool:
    age = artifact_age_days(artifact, today)
    return age is not None and 0 <= age <= MAX_AGE_DAYS


def stale_message(artifact: dict | None) -> str:
    """Plain-English reply when no current basket is held; never a path, module or command."""
    date = None if artifact is None else _prepared_date(artifact)
    text = STALE_PREFIX
    if date is not None:
        text = f"{STALE_PREFIX} The last basket was prepared on {date.isoformat()}."
    return f"{text}\n{result_line(smb.HYPOTHESIS)}"


def shown_holdings(artifact: dict) -> tuple[str, list[dict]]:
    """Which side is shown and its holdings: gated when it holds names, else the baseline."""
    gated = artifact["gated"]["holdings"]
    if gated:
        return ("gated", gated)
    baseline = artifact["baseline"]
    return ("baseline", baseline["holdings"] if baseline["complete"] is True else [])


def _figure_lines(experiment: dict, benchmark_lines: list[str]) -> list[str]:
    if experiment["status"] != "recorded":
        return [f"recorded out-of-sample figures: none ({experiment.get('reason')})"]
    m = experiment["metrics"]
    lines = [
        f"recorded out-of-sample (walk-forward) figures, record {experiment['record_id']}, "
        f"verdict {experiment['verdict']}:"
    ]
    if "net_return" in m:
        lines.append(f"basket net return {m['net_return']:.6f}")
    for line in benchmark_lines:
        lines.append(f"  {line}")
    for role, _ in month_end_returns.PROXY_ROLES:
        key = f"excess_vs_{role}"
        if key in m:
            lines.append(f"  excess vs {role} {float(m[key]):.6f}")
    return lines


def render_artifact(artifact: dict) -> str:
    regime = artifact["regime"]
    lines = [
        f"\U0001F9EA Stock basket {artifact['snapshot_month']} (artifact {artifact['date']}) — {artifact['label']}",
        result_line(smb.HYPOTHESIS),
        f"regime gate: {regime['state']} ({regime['rule']})",
    ]
    which, holdings = shown_holdings(artifact)
    if which == "baseline":
        lines.append(
            f"⚠️ Regime warning: the gate holds cash (state {regime['state']}); showing the "
            f"ungated HIGH-RISK baseline of at least {artifact['baseline']['min_names']} names instead."
        )
    if not holdings and which == "baseline":
        lines.append(f"baseline unavailable: {artifact['baseline']['reason']}")
    for h in holdings:
        lines.append(f"{h['ticker']} [{h['sector']}] {h['weight'] * 100:.2f}%")
    lines.append(f"cash {artifact[which]['cash'] * 100:.2f}%")
    lines.append("")
    lines.extend(_figure_lines(artifact["experiment"], artifact["benchmark_lines"]))
    lines.append("")
    lines.append(RISK_LINE)
    return end_with_not_advice("\n".join(lines))


def record_shown(artifact: dict, ledger_path: str | None = None) -> dict:
    """Record the shown holdings in the tracker once per artifact date; {} when skipped."""
    _, holdings = shown_holdings(artifact)
    if not holdings:
        return {}
    if any(
        e.get("kind") == TRACK_KIND and e.get("entry_date") == artifact["date"]
        for e in tracker.list_baskets(ledger_path)
    ):
        return {}
    alloc = {h["ticker"]: float(h["weight"]) * NOTIONAL_BUDGET for h in holdings}
    return tracker.record_basket(
        TRACK_KIND, alloc, NOTIONAL_BUDGET, asof=artifact["date"], path=ledger_path
    )


def reply(
    *,
    path: Path | None = None,
    today: datetime.date | None = None,
    ledger_path: str | None = None,
) -> str:
    """The bot reply for the stock-basket command; records a fresh shown basket."""
    path = path or basket_artifact.DEFAULT_PATH
    today = today or datetime.date.today()
    artifact = load_artifact(path)
    if artifact is None or not is_fresh(artifact, today):
        return stale_message(artifact)
    text = render_artifact(artifact)
    try:
        record_shown(artifact, ledger_path)
    except OSError:
        logger.warning("stock-basket: failed to record basket", exc_info=True)
    return text
