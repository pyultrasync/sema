import json
import os

import pytest

from ai_sema import basket_command, ledger, news_archive, tracker


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


RESOLVERS = [
    (tracker.LEDGER_ENV, tracker._ledger_path, tracker.DEFAULT_LEDGER),
    (ledger.LEDGER_PATH_ENV, ledger.resolve_ledger_path, ledger.DEFAULT_LEDGER_PATH),
    (news_archive.ARCHIVE_PATH_ENV_VAR, news_archive.resolve_archive_path, news_archive.DEFAULT_ARCHIVE_PATH),
]


@pytest.mark.parametrize("name,resolve,default", RESOLVERS)
def test_unset_resolves_default(monkeypatch, name, resolve, default):
    monkeypatch.delenv(name, raising=False)
    assert resolve() == default


@pytest.mark.parametrize("name,resolve,default", RESOLVERS)
def test_empty_matches_unset(monkeypatch, name, resolve, default):
    monkeypatch.delenv(name, raising=False)
    unset = resolve()
    monkeypatch.setenv(name, "")
    assert resolve() == unset == default


@pytest.mark.parametrize("value", [" ", "\t", "  \n "])
@pytest.mark.parametrize("name,resolve,default", RESOLVERS)
def test_whitespace_matches_unset(monkeypatch, name, resolve, default, value):
    monkeypatch.setenv(name, value)
    assert resolve() == default


@pytest.mark.parametrize("name,resolve,default", RESOLVERS)
def test_non_blank_is_used(monkeypatch, tmp_path, name, resolve, default):
    custom = str(tmp_path / "custom.jsonl")
    monkeypatch.setenv(name, custom)
    assert resolve() == custom


def test_blank_tracker_records_shown_basket(monkeypatch, tmp_path):
    monkeypatch.setenv(tracker.LEDGER_ENV, "")
    artifact = {
        "date": "2026-10-14",
        "gated": {"holdings": [{"ticker": "AAA", "sector": "Technology", "weight": 0.5}]},
        "baseline": {"holdings": [], "complete": True},
    }
    entry = basket_command.record_shown(artifact)
    assert entry["kind"] == basket_command.TRACK_KIND
    assert os.path.exists(tracker.DEFAULT_LEDGER)
    lines = (tmp_path / tracker.DEFAULT_LEDGER).read_text().splitlines()
    assert len(lines) == 1
    stored = json.loads(lines[0])
    assert stored["alloc"] == {"AAA": 0.5 * basket_command.NOTIONAL_BUDGET}
    assert stored["entry_date"] == "2026-10-14"
    assert tracker.list_baskets() == [entry]


def test_blank_archive_collect_writes_default(monkeypatch, tmp_path):
    monkeypatch.setenv(news_archive.ARCHIVE_PATH_ENV_VAR, "")
    monkeypatch.setattr(
        "ai_sema.news.fetch_news",
        lambda *a, **k: [{"title": "t", "link": "http://x", "published_ts": 1.0}],
    )
    assert news_archive.collect() == 1
    assert (tmp_path / news_archive.DEFAULT_ARCHIVE_PATH).exists()
