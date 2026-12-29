"""Single machine-readable owner-value contract surface ("honesty over hype").

Reports, per model/edge, its validation label (one canonical set of
VALIDATED / EXPERIMENTAL / UNVALIDATED) and — for models — its out-of-sample
skill, reading existing published sources (tsmom.VALIDATED_STATS,
tsmom_fast.FAST_VALIDATED_STATS, win_probability.WinProbReport) rather than
re-deriving truth from scattered bot display strings.
"""

from ai_sema.tsmom import VALIDATED_STATS
from ai_sema.tsmom_fast import FAST_VALIDATED_STATS
from ai_sema.win_probability import WinProbReport

# Canonical label set — the ONE source the surface reads. Exactly three values,
# no synonyms/casing variants (the acceptance battery asserts string equality).
VALIDATED = "VALIDATED"
EXPERIMENTAL = "EXPERIMENTAL"
UNVALIDATED = "UNVALIDATED"

# Recorded final-evaluation verdict -> the word shown to the owner. Not a label.
# The one line shown for an experiment that publishes no result.
NO_RESULT_NOTE = "experiment: no result is published"

# Bot commands that report on or manage state and make no market claim, so they carry no label.
BOOKKEEPING_COMMANDS = ("track", "untrack", "status", "help")

# The win-probability model has no committed in-repo out-of-sample backtest yet, so
# it honestly reports the empty OOS report (auc unknown, zero OOS observations) —
# never an in-sample number. Shaped by WinProbReport's own OOS fields.
_WIN_PROB_OOS = WinProbReport(
    horizon=0,
    target=0.0,
    n_oos=0,
    base_rate=0.0,
    auc=None,
    brier=None,
    reliability=[],
    has_skill=False,
)


def owner_value_contract():
    """Return the per-model/edge owner-value contract as a list of entries.

    Each entry is a mapping with "name", "status" (one canonical label) and
    "commands" (the bot commands that surface it).
    Edges carry their published "stats"; model entries carry an "oos_skill"
    mapping exposing at least "auc" and "n_oos".
    """
    return [
        {
            "name": "cross-asset-trend-book",
            "status": VALIDATED,
            "commands": ("trend", "trend-record", "basket", "sell"),
            "stats": VALIDATED_STATS,
        },
        {
            "name": "fast-trend-tilt",
            "status": EXPERIMENTAL,
            "commands": ("basket-fast",),
            "stats": FAST_VALIDATED_STATS,
        },
        {
            "name": "win-probability",
            "status": UNVALIDATED,
            "commands": ("predict",),
            "oos_skill": {"auc": _WIN_PROB_OOS.auc, "n_oos": _WIN_PROB_OOS.n_oos},
        },
        {
            "name": "stock-momentum-basket",
            "status": EXPERIMENTAL,
            "commands": ("stock-basket",),
            "result_note": NO_RESULT_NOTE,
        },
        {
            "name": "basket-canada",
            "status": UNVALIDATED,
            "commands": ("basket-canada",),
        },
        {
            "name": "basket-fast-canada",
            "status": UNVALIDATED,
            "commands": ("basket-fast-canada",),
        },
    ]


def render_label(status: str) -> str:
    """Map a contract status to its user-facing label string.

    Deterministic exact-match: `status` must be one of the three canonical
    labels and is returned verbatim; any other value raises ValueError rather
    than inventing a label.
    """
    if status not in (VALIDATED, EXPERIMENTAL, UNVALIDATED):
        raise ValueError(f"unknown contract status: {status!r}")
    return status


def render_skill_line(oos_skill) -> str:
    """Render the out-of-sample skill line from a model entry's `oos_skill`.

    `oos_skill` is a mapping exposing at least "auc" and "n_oos". When AUC is
    None or there are zero OOS observations the line honestly reports no
    measured skill (never fabricates a figure); otherwise it reports the AUC
    over the OOS observation count.
    """
    auc = oos_skill.get("auc") if oos_skill else None
    n_oos = oos_skill.get("n_oos", 0) if oos_skill else 0
    if auc is None or not n_oos:
        return "out-of-sample skill: none measured (AUC n/a)"
    return f"out-of-sample skill: AUC {auc:.2f} ({n_oos} OOS obs)"


def result_line(name: str) -> str:
    """The result note of the named contract entry; KeyError when it carries none."""
    entries = {entry["name"]: entry for entry in owner_value_contract()}
    return entries[name]["result_note"]


def format_owner_value_status() -> str:
    """Render the canonical per-model/edge owner-value status block.

    Single programmatic surface for every user-facing caller: iterates
    owner_value_contract() and, per entry, emits render_label(status) and —
    for model entries carrying "oos_skill" — render_skill_line(oos_skill), so
    no surface can drift from the contract.
    """
    lines: list[str] = []
    for entry in owner_value_contract():
        line = f"{render_label(entry['status'])}: {entry['name']}"
        oos_skill = entry.get("oos_skill")
        if oos_skill is not None:
            line = f"{line} — {render_skill_line(oos_skill)}"
        result_note = entry.get("result_note")
        if result_note is not None:
            line = f"{line} — {result_note}"
        lines.append(line)
    return "\n".join(lines)
