"""Repository-declared holdout policy loader, pure crossing check and the typed crossing refusal."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

FORMAT_VERSION = 1
DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "holdout_policy.json"

TOP_KEYS = frozenset({"format_version", "policy"})
POLICY_KEYS = frozenset({"reserved_period", "held_out_tickers"})
PERIOD_KEYS = frozenset({"start", "end"})
MULTI_POLICY_KEYS = frozenset({"periods", "held_out_tickers"})
NAMED_PERIOD_KEYS = frozenset({"name", "start", "end", "hypothesis"})
DEVELOPMENT_POLICY_KEYS = frozenset({"periods", "development", "held_out_tickers"})


class HoldoutPolicyError(ValueError):
    """Malformed holdout declaration; the message states the reason."""


class HoldoutCrossingError(RuntimeError):
    """A pinned request crosses the declared holdout; ``reasons`` is the check's reasons."""

    def __init__(self, reasons: tuple[str, ...]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class NoHoldoutPolicy:
    """Explicit no-policy result."""


NO_POLICY = NoHoldoutPolicy()


@dataclass(frozen=True)
class ReservedPeriod:
    name: str
    start: date
    end: date  # inclusive
    hypothesis: str | None  # None: unscoped, refuses every request


@dataclass(frozen=True)
class DevelopmentWindow:
    name: str
    start: date
    end: date  # inclusive
    hypothesis: str  # development data for this hypothesis; never its final test


@dataclass(frozen=True)
class HoldoutPolicy:
    period_start: date | None
    period_end: date | None  # inclusive
    held_out_tickers: frozenset[str]
    periods: tuple[ReservedPeriod, ...] = ()  # named periods, declaration order
    development: tuple[DevelopmentWindow, ...] = ()  # development-data windows, declaration order


@dataclass(frozen=True)
class HoldoutCheck:
    crosses: bool
    reasons: tuple[str, ...]


def _parse_date(label: str, value: object) -> date:
    if type(value) is not str:
        raise HoldoutPolicyError(f"{label} must be a string, got {type(value).__name__}")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise HoldoutPolicyError(f"{label} is not a valid date: {value!r}") from None
    if parsed.isoformat() != value:
        raise HoldoutPolicyError(f"{label} must be strict YYYY-MM-DD, got {value!r}")
    return parsed


def _parse_periods(raw: object) -> tuple[ReservedPeriod, ...]:
    if not isinstance(raw, list):
        raise HoldoutPolicyError("periods must be a list")
    periods: list[ReservedPeriod] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict) or set(entry) != NAMED_PERIOD_KEYS:
            raise HoldoutPolicyError(f"periods[{i}] must be an object with keys {sorted(NAMED_PERIOD_KEYS)}")
        name = entry["name"]
        if type(name) is not str or name == "":
            raise HoldoutPolicyError(f"periods[{i}].name must be a non-empty string, got {name!r}")
        if name in seen:
            raise HoldoutPolicyError(f"duplicate period name {name!r}")
        seen.add(name)
        hypothesis = entry["hypothesis"]
        if hypothesis is not None and (type(hypothesis) is not str or hypothesis == ""):
            raise HoldoutPolicyError(f"period {name}: hypothesis must be null or a non-empty string, got {hypothesis!r}")
        start = _parse_date(f"period {name}.start", entry["start"])
        end = _parse_date(f"period {name}.end", entry["end"])
        if start > end:
            raise HoldoutPolicyError(f"inverted period {name}: start {start.isoformat()} is after end {end.isoformat()}")
        periods.append(ReservedPeriod(name, start, end, hypothesis))
    return tuple(periods)


def _parse_development(raw: object, taken: set[str]) -> tuple[DevelopmentWindow, ...]:
    if not isinstance(raw, list) or not raw:
        raise HoldoutPolicyError("development must be a non-empty list; omit the key to declare none")
    windows: list[DevelopmentWindow] = []
    seen = set(taken)
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict) or set(entry) != NAMED_PERIOD_KEYS:
            raise HoldoutPolicyError(f"development[{i}] must be an object with keys {sorted(NAMED_PERIOD_KEYS)}")
        name = entry["name"]
        if type(name) is not str or name == "":
            raise HoldoutPolicyError(f"development[{i}].name must be a non-empty string, got {name!r}")
        if name in seen:
            raise HoldoutPolicyError(f"duplicate period name {name!r}")
        seen.add(name)
        hypothesis = entry["hypothesis"]
        if type(hypothesis) is not str or hypothesis == "":
            raise HoldoutPolicyError(f"development {name}: hypothesis must be a non-empty string, got {hypothesis!r}")
        start = _parse_date(f"development {name}.start", entry["start"])
        end = _parse_date(f"development {name}.end", entry["end"])
        if start > end:
            raise HoldoutPolicyError(f"inverted development window {name}: start {start.isoformat()} is after end {end.isoformat()}")
        windows.append(DevelopmentWindow(name, start, end, hypothesis))
    return tuple(windows)


def load_holdout_policy(path: Path = DEFAULT_POLICY_PATH) -> HoldoutPolicy | NoHoldoutPolicy:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HoldoutPolicyError(f"cannot read holdout policy {path}: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HoldoutPolicyError(f"invalid JSON in holdout policy {path}: {exc}") from None

    if not isinstance(data, dict) or set(data) != TOP_KEYS:
        raise HoldoutPolicyError(f"top level must be an object with keys {sorted(TOP_KEYS)}")
    version = data["format_version"]
    if type(version) is not int or version != FORMAT_VERSION:
        raise HoldoutPolicyError(f"format_version must be {FORMAT_VERSION}, got {version!r}")

    policy = data["policy"]
    if policy is None:
        return NO_POLICY
    if not isinstance(policy, dict) or set(policy) not in (POLICY_KEYS, MULTI_POLICY_KEYS, DEVELOPMENT_POLICY_KEYS):
        raise HoldoutPolicyError(
            f"policy must be null or an object with keys {sorted(POLICY_KEYS)}, {sorted(MULTI_POLICY_KEYS)} or {sorted(DEVELOPMENT_POLICY_KEYS)}"
        )

    start: date | None = None
    end: date | None = None
    periods: tuple[ReservedPeriod, ...] = ()
    development: tuple[DevelopmentWindow, ...] = ()
    if set(policy) != POLICY_KEYS:
        periods = _parse_periods(policy["periods"])
        if "development" in policy:
            development = _parse_development(policy["development"], {p.name for p in periods})
        has_period = bool(periods) or bool(development)
    else:
        period = policy["reserved_period"]
        if period is not None:
            if not isinstance(period, dict) or set(period) != PERIOD_KEYS:
                raise HoldoutPolicyError(
                    f"reserved_period must be null or an object with keys {sorted(PERIOD_KEYS)}"
                )
            start = _parse_date("reserved_period.start", period["start"])
            end = _parse_date("reserved_period.end", period["end"])
            if start > end:
                raise HoldoutPolicyError(
                    f"inverted reserved period: start {start.isoformat()} is after end {end.isoformat()}"
                )
        has_period = period is not None

    tickers = policy["held_out_tickers"]
    if not isinstance(tickers, list):
        raise HoldoutPolicyError("held_out_tickers must be a list")
    for ticker in tickers:
        if type(ticker) is not str or ticker == "":
            raise HoldoutPolicyError(f"held_out_tickers entries must be non-empty strings, got {ticker!r}")
    if len(set(tickers)) != len(tickers):
        raise HoldoutPolicyError("held_out_tickers contains duplicates")

    if not has_period and not tickers:
        raise HoldoutPolicyError("empty policy; declare policy: null for no policy")

    return HoldoutPolicy(start, end, frozenset(tickers), periods, development)


def check_crossing(
    policy: HoldoutPolicy | NoHoldoutPolicy,
    start: date,
    end: date,
    tickers: Iterable[str],
    *,
    hypothesis: str | None = None,
    final_evaluation: bool = False,
) -> HoldoutCheck:
    if type(start) is not date or type(end) is not date:
        raise TypeError("start and end must be datetime.date instances")
    if start > end:
        raise ValueError(f"inverted request window: {start.isoformat()} is after {end.isoformat()}")
    if hypothesis is not None and (type(hypothesis) is not str or hypothesis == ""):
        raise ValueError(
            f"hypothesis must be None or a non-empty string, got {hypothesis!r}"
        )
    if type(final_evaluation) is not bool:
        raise TypeError("final_evaluation must be a bool")
    requested = frozenset(tickers)
    if isinstance(policy, NoHoldoutPolicy):
        return HoldoutCheck(False, ())

    reasons: list[str] = []
    if (
        policy.period_start is not None
        and start <= policy.period_end
        and end >= policy.period_start
    ):
        reasons.append(
            f"window {start.isoformat()}..{end.isoformat()} overlaps reserved period "
            f"{policy.period_start.isoformat()}..{policy.period_end.isoformat()}"
        )
    for period in policy.periods:
        if period.hypothesis is not None and hypothesis is not None and period.hypothesis != hypothesis:
            continue
        if start <= period.end and end >= period.start:
            reason = (
                f"window {start.isoformat()}..{end.isoformat()} overlaps reserved period "
                f"{period.name} {period.start.isoformat()}..{period.end.isoformat()}"
            )
            if period.hypothesis is not None:
                reason += f" reserved for hypothesis {period.hypothesis}"
                if hypothesis is None:
                    reason += "; request names no hypothesis"
            reasons.append(reason)
    if final_evaluation:
        for window in policy.development:
            if hypothesis is not None and window.hypothesis != hypothesis:
                continue
            if start <= window.end and end >= window.start:
                reason = (
                    f"final evaluation window {start.isoformat()}..{end.isoformat()} overlaps development window "
                    f"{window.name} {window.start.isoformat()}..{window.end.isoformat()}: "
                    f"development data for hypothesis {window.hypothesis}, never its final test"
                )
                if hypothesis is None:
                    reason += "; request names no hypothesis"
                reasons.append(reason)
    for ticker in sorted(requested & policy.held_out_tickers):
        reasons.append(f"ticker {ticker} is held out")
    return HoldoutCheck(bool(reasons), tuple(reasons))
