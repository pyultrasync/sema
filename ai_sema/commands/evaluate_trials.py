"""Evaluate-trials command: evaluate saved score series by hand, with multi-trial statistics when K >= 2.

Reads pickles only and writes nothing: no snapshot, no registry record, no output file.
"""
from __future__ import annotations

from pathlib import Path

import click
import pandas as pd

from ai_sema import basket_trial, feature_panel, multi_trial, score_evaluator, score_trainer

NAME = "evaluate-trials"
INDEX_CONTEXT_LABEL = "[CONTEXT ONLY: not used by any bar or promotion decision]"
UNGATED_LABEL = "[UNGATED: no bar or promotion decision reads this; benchmark net of its own turnover cost]"
UNGATED_BAR_NAME = "multiple-trial bar"


class TrialSourceRefused(Exception):
    """A trial spec, input file or sub-period could not be used."""


def _ungated_lines(spec: str, alpha, t, reason, trial_count: int | None) -> list[str]:
    """The two UNGATED ols_alpha lines of one trial; a below/clears verdict only when trial_count is given."""
    if reason is not None:
        return [
            f"trial {spec}: ungated ols_alpha=insufficient data ({reason}) {UNGATED_LABEL}",
            f"trial {spec}: ungated ols_alpha_t=insufficient data ({reason}) {UNGATED_LABEL}",
        ]
    verdict = ""
    if trial_count is not None:
        bar = multi_trial.bonferroni_bar(trial_count)
        verdict = f" {'clears' if t >= bar else 'below'} the {UNGATED_BAR_NAME} {bar:.2f} at trial count {trial_count}"
    return [
        f"trial {spec}: ungated ols_alpha={alpha:.4f} {UNGATED_LABEL}",
        f"trial {spec}: ungated ols_alpha_t={t:.2f}{verdict} {UNGATED_LABEL}",
    ]


def _load(path_text: str) -> object:
    try:
        return pd.read_pickle(Path(path_text))
    except FileNotFoundError:
        raise TrialSourceRefused(f"no file {path_text}") from None


def _trial_scores(spec: str, features_path: str | None) -> pd.Series:
    """One trial's (month, ticker) scores from `feature:<column>` or `<trainer-output path>:<family>`."""
    source, sep, column = spec.rpartition(":")
    if sep == "":
        raise TrialSourceRefused(f"trial {spec} is not feature:<column> or <path>:<family>")
    if source == "feature":
        if features_path is None:
            raise TrialSourceRefused(f"trial {spec} needs --features")
        if column not in feature_panel.FEATURES:
            raise TrialSourceRefused(f"trial {spec}: {column} is not one of {', '.join(feature_panel.FEATURES)}")
        frame = _load(features_path)
    else:
        if column not in score_trainer.FAMILIES:
            raise TrialSourceRefused(f"trial {spec}: {column} is not one of {', '.join(score_trainer.FAMILIES)}")
        frame = _load(source)
    if not isinstance(frame, pd.DataFrame) or column not in frame.columns:
        raise TrialSourceRefused(f"trial {spec}: the file holds no {column} column")
    return frame[column]


def _sub_periods(values) -> dict | None:
    """NAME:YYYY-MM:YYYY-MM values as {name: (first, last)}; None when none are given."""
    if not values:
        return None
    periods: dict[str, tuple[str, str]] = {}
    for value in values:
        parts = value.split(":")
        if len(parts) != 3:
            raise TrialSourceRefused(f"sub-period {value} is not NAME:YYYY-MM:YYYY-MM")
        name, first, last = parts
        if not (feature_panel._well_formed(first) and feature_panel._well_formed(last)) or first > last:
            raise TrialSourceRefused(f"sub-period {value} needs FIRST <= LAST, both YYYY-MM")
        if name in periods:
            raise TrialSourceRefused(f"sub-period name {name} is repeated")
        periods[name] = (first, last)
    return periods


def _common(scores: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """With two or more trials, keep only formation months every trial scores."""
    if len(scores) < 2:
        return scores
    months = [set(s.dropna().index.get_level_values(0)) for s in scores.values()]
    common = sorted(set.intersection(*months))
    if not common:
        raise TrialSourceRefused("the trials share no scored formation month")
    return {spec: s[s.index.get_level_values(0).isin(common)] for spec, s in scores.items()}


def _compute(trials, features, returns, top_n, sub_period, blocks, trial_count) -> tuple[dict, dict | None, dict, dict]:
    """Every evaluation, statistic, context-only index figure and ungated figure, or a refusal, before anything is printed."""
    if trial_count is not None and trial_count < 1:
        raise TrialSourceRefused(f"--trial-count must be an int >= 1, got {trial_count}")
    if not trials:
        raise TrialSourceRefused("give one or more --trial")
    if returns is None:
        raise TrialSourceRefused("give --returns")
    if len(set(trials)) != len(trials):
        raise TrialSourceRefused("a --trial is repeated")
    periods = _sub_periods(sub_period)
    scores = {spec: _trial_scores(spec, features) for spec in trials}
    for s in scores.values():
        score_trainer.check_cap(set(s.dropna().index.get_level_values(0)))
    panel = _load(returns)
    if not isinstance(panel, pd.DataFrame):
        raise TrialSourceRefused(f"--returns {returns} is not a DataFrame")
    panel = panel.loc[[r for r in panel.index if r <= score_trainer.REALISED_CAP]]
    scores = _common(scores)
    evaluations = {
        spec: score_evaluator.evaluate(s, panel, top_n=top_n, sub_periods=periods) for spec, s in scores.items()
    }
    context = {spec: score_evaluator.index_context(e.net_excess.index, panel) for spec, e in evaluations.items()}
    ungated = {spec: score_evaluator.ungated_alpha(e.basket_net, e.costed_benchmark) for spec, e in evaluations.items()}
    if len(evaluations) < 2:
        return evaluations, None, context, ungated
    matrix = pd.concat({spec: e.net_excess for spec, e in evaluations.items()}, axis=1)
    stats = {
        "bar": multi_trial.bonferroni_bar(len(evaluations)),
        "dsr": multi_trial.deflated_sharpe(matrix),
        "pbo": multi_trial.cscv_pbo(matrix, blocks),
    }
    return evaluations, stats, context, ungated


@click.command(NAME)
@click.option("--trial", "trials", multiple=True, help="feature:<column> or <trainer-output pickle>:<family>; repeat per trial.")
@click.option("--features", default=None, help="Feature-panel pickle, for feature:<column> trials.")
@click.option("--returns", default=None, help="Return-panel pickle.")
@click.option("--top-n", "top_n", type=int, default=20, help="Names held per month (default 20).")
@click.option("--sub-period", "sub_period", multiple=True, help="NAME:YYYY-MM:YYYY-MM on formation months; repeatable.")
@click.option("--blocks", type=int, default=multi_trial.DEFAULT_BLOCKS, help="CSCV block count, even (default 16).")
@click.option(
    "--trial-count",
    "trial_count",
    type=int,
    default=None,
    help="Trials tried so far; adds an UNGATED below/clears verdict against the multiple-trial bar (int >= 1).",
)
@click.pass_context
def evaluate_trials(ctx, trials, features, returns, top_n, sub_period, blocks, trial_count) -> None:
    """Evaluate saved score trials; with two or more, add the Bonferroni bar, deflated Sharpe and CSCV PBO."""
    try:
        evaluations, stats, context, ungated = _compute(trials, features, returns, top_n, sub_period, blocks, trial_count)
    except (
        TrialSourceRefused,
        score_trainer.ScoreTrainerRefused,
        score_evaluator.EvaluationRefused,
        multi_trial.MultiTrialRefused,
    ) as exc:
        click.echo(f"{NAME}: " + " ".join(str(exc).split()), err=True)
        ctx.exit(2)
        return
    for spec in trials:
        e = evaluations[spec]
        tag = "" if e.net_excess_basis is None else f" [{e.net_excess_basis}]"
        click.echo(
            f"trial {spec}: months={len(e.net_excess)} rank_ic_mean={e.rank_correlation_mean:.4f} "
            f"rank_ic_t={e.rank_correlation_t:.2f} net_excess_mean={e.net_excess_mean:.4f}{tag} "
            f"mean_turnover={e.mean_turnover:.4f}"
        )
        for name, value in e.sub_period_means.items():
            click.echo(f"trial {spec}: sub_period {name} rank_ic_mean={value:.4f}")
        index_return, index_sharpe = context[spec]
        shown_return = "unavailable" if index_return is None else f"{index_return:.4f}"
        shown_sharpe = "unavailable" if index_sharpe is None else f"{index_sharpe:.2f}"
        click.echo(f"trial {spec}: index {basket_trial.SP_PROXY_ROLE} return={shown_return} {INDEX_CONTEXT_LABEL}")
        click.echo(f"trial {spec}: index {basket_trial.SP_PROXY_ROLE} sharpe={shown_sharpe} {INDEX_CONTEXT_LABEL}")
        alpha, t, reason = ungated[spec]
        for line in _ungated_lines(spec, alpha, t, reason, trial_count):
            click.echo(line)
    if stats is None:
        return
    click.echo(f"trials: K={len(evaluations)} bonferroni_bar={stats['bar']:.2f}")
    for spec in trials:
        basis = evaluations[spec].net_excess_basis
        click.echo(f"trial {spec}: deflated_sharpe={stats['dsr'][spec]:.4f}" + ("" if basis is None else f" [{basis}]"))
    basis = evaluations[trials[0]].net_excess_basis
    click.echo(f"pbo: blocks={blocks} value={stats['pbo']:.4f}" + ("" if basis is None else f" [{basis}]"))
