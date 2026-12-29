"""evaluate-trials command: matches the evaluator and the multi-trial statistics, refuses in one line, writes nothing."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from click.testing import CliRunner

from ai_sema import (
    basket_trial,
    experiment_registry,
    feature_panel,
    month_end_returns,
    multi_trial,
    score_evaluator,
    score_trainer,
)
from ai_sema.cli import cli
from ai_sema.commands import evaluate_trials

TICKERS = [f"T{i:02d}" for i in range(30)]
FEATURE_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2012-01", "2017-11", freq="M")]
TRAINER_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2014-01", "2017-11", freq="M")]
PANEL_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2012-01", "2018-03", freq="M")]


def _frame(months, columns, seed: int) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([months, TICKERS], names=list(feature_panel.INDEX_NAMES))
    values = np.random.default_rng(seed).random((len(index), len(columns)))
    return pd.DataFrame(values, index=index, columns=list(columns), dtype="float64")


def _panel(features: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Return of month m+1 is standardised momentum at m plus unit noise, scaled small."""
    rng = np.random.default_rng(seed)
    momentum = features["momentum"].unstack("ticker").reindex(columns=TICKERS)
    shifted = momentum.copy()
    shifted.index = [score_trainer._realised(m) for m in momentum.index]
    shifted = shifted.reindex(PANEL_MONTHS).fillna(0.5)
    noise = rng.standard_normal((len(PANEL_MONTHS), len(TICKERS)))
    rets = 0.02 * ((shifted.to_numpy() - 0.5) / 0.29 + noise)
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in TICKERS])
    returns = pd.DataFrame(rets, index=PANEL_MONTHS, columns=cols)
    delisted = pd.DataFrame(False, index=PANEL_MONTHS, columns=cols)
    return pd.concat({"return": returns, "delisted": delisted}, axis=1)


def _inputs(root: Path, trainer: pd.DataFrame | None = None) -> dict[str, str]:
    features = _frame(FEATURE_MONTHS, feature_panel.FEATURES, seed=7)
    trainer = _frame(TRAINER_MONTHS, score_trainer.FAMILIES, seed=8) if trainer is None else trainer
    paths = {"features": root / "features.pkl", "trainer": root / "trainer.pkl", "returns": root / "returns.pkl"}
    pd.to_pickle(features, paths["features"])
    pd.to_pickle(trainer, paths["trainer"])
    pd.to_pickle(_panel(features), paths["returns"])
    return {k: str(v) for k, v in paths.items()}


def _run(args):
    return CliRunner().invoke(cli, ["evaluate-trials", *args])


def _lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def _assert_one_refusal(run, contains: str = "") -> None:
    assert run.exit_code == 2
    lines = _lines(run.output)
    assert len(lines) == 1 and lines[0].startswith("evaluate-trials: ")
    assert contains in lines[0]
    assert "Traceback" not in run.output


def test_matches_evaluator_and_stats(tmp_path):
    paths = _inputs(tmp_path)
    ridge = f"{paths['trainer']}:ridge"
    run = _run([
        "--trial", "feature:momentum", "--trial", ridge, "--returns", paths["returns"],
        "--features", paths["features"], "--top-n", "5", "--blocks", "4",
    ])
    assert run.exit_code == 0, run.output
    features, trainer = pd.read_pickle(paths["features"]), pd.read_pickle(paths["trainer"])
    panel = pd.read_pickle(paths["returns"]).loc[[m for m in PANEL_MONTHS if m <= "2017-12"]]
    common = features.index.get_level_values(0).isin(TRAINER_MONTHS)
    scores = {"feature:momentum": features["momentum"][common], ridge: trainer["ridge"]}
    evaluations = {spec: score_evaluator.evaluate(s, panel, top_n=5) for spec, s in scores.items()}
    expected = []
    for spec, e in evaluations.items():
        assert len(e.net_excess) == len(TRAINER_MONTHS)
        tag = "" if e.net_excess_basis is None else f" [{e.net_excess_basis}]"
        expected.append(
            f"trial {spec}: months={len(e.net_excess)} rank_ic_mean={e.rank_correlation_mean:.4f} "
            f"rank_ic_t={e.rank_correlation_t:.2f} net_excess_mean={e.net_excess_mean:.4f}{tag} "
            f"mean_turnover={e.mean_turnover:.4f}"
        )
        expected += [f"trial {spec}: sub_period {n} rank_ic_mean={v:.4f}" for n, v in e.sub_period_means.items()]
        expected += [
            f"trial {spec}: index sp500-proxy return=unavailable {evaluate_trials.INDEX_CONTEXT_LABEL}",
            f"trial {spec}: index sp500-proxy sharpe=unavailable {evaluate_trials.INDEX_CONTEXT_LABEL}",
        ]
        alpha, t, reason = score_evaluator.ungated_alpha(e.basket_net, e.costed_benchmark)
        assert reason is None
        expected += [
            f"trial {spec}: ungated ols_alpha={alpha:.4f} {evaluate_trials.UNGATED_LABEL}",
            f"trial {spec}: ungated ols_alpha_t={t:.2f} {evaluate_trials.UNGATED_LABEL}",
        ]
    matrix = pd.concat({spec: e.net_excess for spec, e in evaluations.items()}, axis=1)
    dsr = multi_trial.deflated_sharpe(matrix)
    expected.append(f"trials: K=2 bonferroni_bar={multi_trial.bonferroni_bar(2):.2f}")
    expected += [f"trial {spec}: deflated_sharpe={dsr[spec]:.4f}{tag}" for spec in scores]
    expected.append(f"pbo: blocks=4 value={multi_trial.cscv_pbo(matrix, 4):.4f}{tag}")
    assert _lines(run.output) == expected


def test_sub_periods_printed(tmp_path):
    paths = _inputs(tmp_path)
    run = _run([
        "--trial", f"{paths['trainer']}:boosted_tree", "--returns", paths["returns"],
        "--sub-period", "late:2016-01:2017-11", "--sub-period", "early:2014-01:2015-12",
    ])
    assert run.exit_code == 0, run.output
    lines = _lines(run.output)
    assert [line.split(": ", 1)[1].split(" rank")[0] for line in lines[1:3]] == ["sub_period late", "sub_period early"]


def test_single_trial_no_multi_lines(tmp_path):
    paths = _inputs(tmp_path)
    run = _run(["--trial", f"{paths['trainer']}:boosted_ranker", "--returns", paths["returns"]])
    assert run.exit_code == 0, run.output
    assert "bonferroni_bar" not in run.output and "pbo" not in run.output and "deflated_sharpe" not in run.output
    assert _lines(run.output)[0].startswith(f"trial {paths['trainer']}:boosted_ranker: months=47 ")


def test_bare_run_one_line():
    _assert_one_refusal(_run([]), "give one or more --trial")


def test_cap_crossing_refused(tmp_path):
    crossing = _frame([*TRAINER_MONTHS, "2017-12"], score_trainer.FAMILIES, seed=8)
    paths = _inputs(tmp_path, trainer=crossing)
    run = _run([
        "--trial", "feature:momentum", "--trial", f"{paths['trainer']}:ridge",
        "--returns", paths["returns"], "--features", paths["features"],
    ])
    _assert_one_refusal(run, "cap-crossing")
    assert "trial " not in run.output


def test_writes_nothing(tmp_path, monkeypatch):
    registry = tmp_path / "experiments.jsonl"
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(registry))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    paths = _inputs(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    run = _run([
        "--trial", "feature:reversal", "--trial", f"{paths['trainer']}:ridge",
        "--returns", paths["returns"], "--features", paths["features"], "--blocks", "4",
    ])
    assert run.exit_code == 0, run.output
    assert sorted(tmp_path.rglob("*")) == before
    assert not registry.exists()


def test_bad_sources_refused(tmp_path):
    paths = _inputs(tmp_path)
    base = ["--returns", paths["returns"], "--features", paths["features"]]
    cases = [
        (["--trial", "feature:not_a_feature"], "not_a_feature"),
        (["--trial", f"{paths['trainer']}:lasso"], "lasso"),
        (["--trial", f"{tmp_path / 'missing.pkl'}:ridge"], "no file"),
        (["--trial", "momentum"], "momentum"),
        (["--trial", "feature:momentum", "--trial", "feature:momentum"], "repeated"),
        (["--trial", "feature:momentum", "--sub-period", "bad:2015-13:2016-01"], "sub-period"),
        (["--trial", "feature:momentum", "--blocks", "3", "--trial", "feature:reversal"], "blocks"),
    ]
    for args, contains in cases:
        _assert_one_refusal(_run([*args, *base]), contains)
    _assert_one_refusal(_run(["--trial", "feature:momentum"]), "--returns")


def _with_proxy(panel: pd.DataFrame) -> pd.DataFrame:
    """The panel plus the sp500 proxy return column, deterministic values aligned to PANEL_MONTHS."""
    panel = panel.copy()
    values = np.random.default_rng(5).normal(0.01, 0.04, len(PANEL_MONTHS))
    panel[("return", "sp500-proxy", month_end_returns.SP500_PROXY)] = pd.Series(values, index=PANEL_MONTHS)
    return panel


def test_index_context_figures_shown(tmp_path):
    paths = _inputs(tmp_path)
    panel = _with_proxy(pd.read_pickle(paths["returns"]))
    pd.to_pickle(panel, paths["returns"])
    spec = f"{paths['trainer']}:ridge"
    run = _run(["--trial", spec, "--returns", paths["returns"]])
    assert run.exit_code == 0, run.output
    realised = [score_trainer._realised(m) for m in TRAINER_MONTHS]
    assert realised[0] == "2014-02" and realised[-1] == "2017-12"
    values = [float(panel.loc[m, ("return", "sp500-proxy", month_end_returns.SP500_PROXY)]) for m in realised]
    label = evaluate_trials.INDEX_CONTEXT_LABEL
    index_lines = [line for line in _lines(run.output) if " index sp500-proxy " in line]
    assert index_lines == [
        f"trial {spec}: index sp500-proxy return={basket_trial.compounded_return(values):.4f} {label}",
        f"trial {spec}: index sp500-proxy sharpe={basket_trial.annualised_sharpe(values):.2f} {label}",
    ]


def test_index_context_unavailable_without_series(tmp_path):
    paths = _inputs(tmp_path)
    run = _run(["--trial", f"{paths['trainer']}:ridge", "--returns", paths["returns"]])
    assert run.exit_code == 0, run.output
    index_lines = [line for line in _lines(run.output) if " index sp500-proxy " in line]
    assert len(index_lines) == 2
    assert "return=unavailable" in index_lines[0] and "sharpe=unavailable" in index_lines[1]
    for line in index_lines:
        assert line.endswith(evaluate_trials.INDEX_CONTEXT_LABEL)
        assert not re.search(r"(return|sharpe)=\d", line)


def test_index_series_changes_no_existing_line(tmp_path):
    paths = _inputs(tmp_path)
    args = [
        "--trial", "feature:momentum", "--trial", f"{paths['trainer']}:ridge", "--returns", paths["returns"],
        "--features", paths["features"], "--blocks", "4",
    ]
    without = _run(args)
    pd.to_pickle(_with_proxy(pd.read_pickle(paths["returns"])), paths["returns"])
    with_proxy = _run(args)
    assert without.exit_code == 0 and with_proxy.exit_code == 0, without.output + with_proxy.output
    def kept(run):
        return [line for line in _lines(run.output) if " index sp500-proxy " not in line]
    assert kept(without) == kept(with_proxy)
    assert any("bonferroni_bar" in line for line in kept(without))
    assert "return=unavailable" in without.output and "return=unavailable" not in with_proxy.output
