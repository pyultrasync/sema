import time

from ai_sema import news


class _Feed:
    """Mimics feedparser's parsed result: .feed.title and .entries."""

    def __init__(self, title, entries):
        self.feed = {"title": title}
        self.entries = entries


def _entry(title, published_struct=None, updated_struct=None, summary="s", link="http://x"):
    e = {"title": title, "summary": summary, "link": link}
    if published_struct is not None:
        e["published_parsed"] = published_struct
    if updated_struct is not None:
        e["updated_parsed"] = updated_struct
    return e


# struct_time (UTC) fixtures with known epoch ordering.
T_EARLY = time.gmtime(1_700_000_000)
T_MID = time.gmtime(1_700_100_000)
T_LATE = time.gmtime(1_700_200_000)


def _patch_parse(monkeypatch, feed):
    monkeypatch.setattr(news, "_parse_feed", lambda url: feed)


def test_records_sorted_ascending_and_have_all_fields(monkeypatch):
    feed = _Feed(
        "Acme Wire",
        [
            _entry("late", published_struct=T_LATE),
            _entry("early", published_struct=T_EARLY),
            _entry("mid", published_struct=T_MID),
        ],
    )
    _patch_parse(monkeypatch, feed)
    out = news.fetch_news(["http://feed"])
    assert [r["title"] for r in out] == ["early", "mid", "late"]
    assert [r["published_ts"] for r in out] == sorted(r["published_ts"] for r in out)
    for r in out:
        assert set(r) == {"title", "summary", "published_ts", "source", "link"}
        assert isinstance(r["published_ts"], float)


def test_undated_entries_dropped(monkeypatch):
    feed = _Feed("Acme Wire", [_entry("dated", published_struct=T_MID), _entry("undated")])
    _patch_parse(monkeypatch, feed)
    out = news.fetch_news(["http://feed"])
    assert [r["title"] for r in out] == ["dated"]


def test_updated_parsed_used_when_published_absent(monkeypatch):
    feed = _Feed("Acme Wire", [_entry("upd", updated_struct=T_MID)])
    _patch_parse(monkeypatch, feed)
    out = news.fetch_news(["http://feed"])
    assert len(out) == 1 and out[0]["published_ts"] == float(__import__("calendar").timegm(T_MID))


def test_since_filter(monkeypatch):
    feed = _Feed(
        "Acme Wire",
        [_entry("early", published_struct=T_EARLY), _entry("late", published_struct=T_LATE)],
    )
    _patch_parse(monkeypatch, feed)
    cutoff = float(__import__("calendar").timegm(T_MID))
    out = news.fetch_news(["http://feed"], since=cutoff)
    assert [r["title"] for r in out] == ["late"]


def test_source_is_feed_title(monkeypatch):
    feed = _Feed("Acme Wire", [_entry("a", published_struct=T_MID)])
    _patch_parse(monkeypatch, feed)
    assert news.fetch_news(["http://feed"])[0]["source"] == "Acme Wire"


def test_source_falls_back_to_url(monkeypatch):
    feed = _Feed("", [_entry("a", published_struct=T_MID)])
    _patch_parse(monkeypatch, feed)
    assert news.fetch_news(["http://feed"])[0]["source"] == "http://feed"


def test_feed_urls_from_env(monkeypatch):
    monkeypatch.setenv(news.FEEDS_ENV_VAR, "http://a , http://b ,")
    assert news.get_feed_urls() == ["http://a", "http://b"]


def test_feed_urls_default_when_env_unset(monkeypatch):
    monkeypatch.delenv(news.FEEDS_ENV_VAR, raising=False)
    assert news.get_feed_urls() == list(news.DEFAULT_FEEDS)
