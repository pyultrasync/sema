"""Slow test tier, assigned here so no test file (and no frozen evaluation file) is edited.

The default run deselects the tier. `-m slow` selects it (its own CI job), and a slow
test or file named explicitly on the command line still runs.

The tests that ask git about the source tree are skipped here too, only when the source
root holds no .git entry (a folder in a clone, a file in a linked worktree).
"""

from pathlib import Path

import pandas as pd
import pytest

SLOW_FILES = frozenset({
    "tests/test_panel_build_scale.py",
    "tests/test_score_trainer.py",
    "tests/test_score_trainer_config.py",
})
SLOW_TESTS = frozenset({
    "tests/test_bulk_export_read_scale.py::test_one_year_read_under_bound",
    "tests/test_evaluate_trials_command.py::test_matches_evaluator_and_stats",
    "tests/test_feature_panel.py::test_shuffled_rebuild_bytes_identical",
    "tests/test_month_end_returns.py::test_month_index_is_union_of_series_months",
    "tests/test_month_end_returns.py::test_second_run_fetches_only_new_months_and_appends",
    "tests/test_predict.py::test_edge_label_rare_without_a_pattern",
    "tests/test_predict.py::test_planted_pattern_earns_label_at_reply_settings",
    "tests/test_predict.py::test_predict_ticker_us_via_injected_fetch",
    "tests/test_runner_basket_trial.py::test_deflated_significance_monotone_in_trials",
    "tests/test_runner_basket_trial.py::test_explicit_gate_on_digests_as_omitted",
    "tests/test_runner_basket_trial.py::test_gate_off_holds_basket_in_closed_months",
    "tests/test_runner_basket_trial.py::test_higher_cost_never_raises_net_return",
    "tests/test_runner_basket_trial.py::test_request_without_new_settings_matches_pin",
    "tests/test_runner_basket_trial.py::test_shuffled_returns_excess_near_zero",
    "tests/test_runner_final_evaluation.py::test_final_floor_and_gate_off_match_trial",
    "tests/test_runner_final_evaluation.py::test_final_without_new_settings_matches_pin",
    "tests/test_search_loop.py::test_never_reads_after_2012_12",
    "tests/test_search_loop.py::test_noise_only_pauses_champion_unchanged",
    "tests/test_search_loop.py::test_one_record_per_trial",
    "tests/test_search_loop.py::test_planted_signal_promoted",
    "tests/test_search_loop.py::test_shuffled_null_deterministic",
    "tests/test_snapshot_refresh.py::test_no_credentials_one_line",
    "tests/test_snapshot_refresh.py::test_purge_removes_everything_refresh_wrote",
    "tests/test_snapshot_refresh.py::test_refresh_adds_one_month_through_command",
    "tests/test_snapshot_refresh.py::test_second_run_adds_nothing",
    "tests/test_tsmom_fast.py::test_fast_basket_rows_allocates_and_attaches_holds",
    "tests/test_tsmom_fast.py::test_fast_basket_rows_empty_budget",
    "tests/test_tsmom_fast.py::test_todays_fast_book_deterministic",
    "tests/test_tsmom_fast.py::test_todays_fast_book_normal",
    "tests/test_waterfill.py::test_cap_to_fixpoint_matches_old_where_old_converges",
    "tests/test_win_probability.py::test_walk_forward_on_random_walk_is_honest",
    "tests/test_win_probability.py::test_walk_forward_reports_valid_metrics_and_skill_when_present",
})
GIT_TESTS = frozenset({
    "tests/test_rebuild_resume.py::test_download_root_gitignored",
    "tests/test_settings_template.py::test_template_is_tracked",
    "tests/test_snapshot_store.py::test_default_root_is_gitignored",
})
NO_CHECKOUT = "the source is not a git checkout"


@pytest.fixture(autouse=True)
def _temporary_trend_book_store(tmp_path, monkeypatch):
    """Give every test its own trend book store, never the repo's state/ folder."""
    from ai_sema import trend_book_store

    monkeypatch.setattr(trend_book_store, "DEFAULT_ROOT", tmp_path / "trend-books")


@pytest.fixture(autouse=True)
def _temporary_snapshot_store(tmp_path, monkeypatch):
    """Point the snapshot store at the test's own folder and fail any write outside it."""
    from ai_sema import snapshot_store

    to_pickle = pd.to_pickle

    def guarded(obj, path, *args, **kwargs):
        if not Path(path).resolve().is_relative_to(tmp_path.resolve()):
            pytest.fail(f"snapshot written outside the test's own temporary store: {path}")
        return to_pickle(obj, path, *args, **kwargs)

    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", tmp_path / "snapshots")
    monkeypatch.setattr(pd, "to_pickle", guarded)


@pytest.fixture(autouse=True)
def _no_public_trend_destination(monkeypatch):
    """Keep a developer's real public destination and disclosure out of every test."""
    for name in ("PUBLIC_TREND_CHAT_ID", "PUBLIC_TREND_DISCLOSURE", "PUBLIC_TREND_DATA_CREDIT"):
        monkeypatch.delenv(name, raising=False)


def _is_slow(nodeid: str) -> bool:
    base = nodeid.split("[", 1)[0]
    return base.split("::", 1)[0] in SLOW_FILES or base in SLOW_TESTS


def _explicit(config) -> frozenset[str]:
    root = config.rootpath.resolve()
    keys = set()
    for arg in config.args:
        path, sep, rest = arg.partition("::")
        resolved = (config.invocation_params.dir / path).resolve()
        if resolved.is_relative_to(root):
            keys.add(resolved.relative_to(root).as_posix() + sep + rest)
    return frozenset(keys)


def _kept(nodeid: str, explicit: frozenset[str], markexpr: str) -> bool:
    if "slow" in markexpr.split():
        return True
    base = nodeid.split("[", 1)[0]
    return nodeid in explicit or base in explicit or base.split("::", 1)[0] in explicit


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    explicit = _explicit(config)
    has_checkout = (config.rootpath / ".git").exists()
    kept, deselected = [], []
    for item in items:
        if item.nodeid in GIT_TESTS and not has_checkout:
            item.add_marker(pytest.mark.skip(reason=NO_CHECKOUT))
        if _is_slow(item.nodeid):
            item.add_marker(pytest.mark.slow)
            if not _kept(item.nodeid, explicit, config.option.markexpr):
                deselected.append(item)
                continue
        kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
