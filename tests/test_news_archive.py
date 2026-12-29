import pytest
from ai_sema import news_archive


def _rec(title, ts, link="", summary="s", source="src"):
    return {"title": title, "summary": summary, "published_ts": float(ts), "source": source, "link": link}


def test_append_is_idempotent(tmp_path):
    path = str(tmp_path / "arch.jsonl")
    recs = [_rec("a", 100.0, "http://a"), _rec("b", 200.0, "http://b"), _rec("c", 300.0, "http://c")]
    assert news_archive.append_news(recs, path) == 3
    assert news_archive.append_news(recs, path) == 0


def test_append_creates_parent_dir(tmp_path):
    path = str(tmp_path / "state" / "news_archive.jsonl")
    recs = [_rec("x", 1.0, "http://x")]
    count = news_archive.append_news(recs, path)
    assert count == 1
    import os
    assert os.path.exists(path)


def test_load_missing_returns_empty(tmp_path):
    assert news_archive.load_archive(str(tmp_path / "nope.jsonl")) == []


def test_roundtrip_sorted(tmp_path):
    path = str(tmp_path / "rt.jsonl")
    recs = [_rec("c", 300.0, "http://c"), _rec("a", 100.0, "http://a"), _rec("b", 200.0, "http://b")]
    news_archive.append_news(recs, path)
    loaded = news_archive.load_archive(path)
    ts_list = [r["published_ts"] for r in loaded]
    assert ts_list == sorted(ts_list)
    assert len(loaded) == 3


def test_dedup_by_link(tmp_path):
    path = str(tmp_path / "dedup.jsonl")
    # Same non-empty link -> only 1 written
    same_link = [_rec("title1", 100.0, "http://same"), _rec("title2", 200.0, "http://same")]
    written = news_archive.append_news(same_link, path)
    assert written == 1
    # Empty link, distinct (title, ts) -> both written
    path2 = str(tmp_path / "dedup2.jsonl")
    empty_link = [_rec("titleA", 100.0, ""), _rec("titleB", 200.0, "")]
    written2 = news_archive.append_news(empty_link, path2)
    assert written2 == 2


def test_records_as_of_excludes_future(tmp_path):
    path = str(tmp_path / "asof.jsonl")
    recs = [_rec("a", 100.0, "http://a"), _rec("b", 200.0, "http://b"), _rec("c", 300.0, "http://c")]
    news_archive.append_news(recs, path)
    archive = news_archive.load_archive(path)
    result = news_archive.records_as_of(archive, 200.0)
    ts_list = [r["published_ts"] for r in result]
    assert ts_list == sorted(ts_list)
    assert all(ts <= 200.0 for ts in ts_list)
    assert 300.0 not in ts_list
    assert len(result) == 2


def test_collect_uses_mock_fetch_and_env_path(tmp_path, monkeypatch):
    synthetic = [_rec("n1", 1.0, "http://n1"), _rec("n2", 2.0, "http://n2")]
    monkeypatch.setattr("ai_sema.news.fetch_news", lambda: synthetic)
    monkeypatch.setenv("NEWS_ARCHIVE_PATH", str(tmp_path / "c.jsonl"))
    assert news_archive.collect() == 2
    assert news_archive.collect() == 0
