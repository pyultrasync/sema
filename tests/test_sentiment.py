"""Behavioral tests for ai_sema.sentiment."""
import ai_sema.sentiment as sentiment


def test_score_news_preserves_order_and_passes_through_float(monkeypatch):
    monkeypatch.setattr("ai_sema.llm.score_text", lambda text: 0.5)
    records = [
        {"title": "a", "summary": "s1", "published_ts": 1.0, "source": "x", "link": "l1"},
        {"title": "b", "summary": "s2", "published_ts": 2.0, "source": "x", "link": "l2"},
    ]
    scored = sentiment.score_news(records)
    assert [r["title"] for r in scored] == ["a", "b"]
    assert all(isinstance(r["sentiment"], float) for r in scored)
    assert all(r["sentiment"] == 0.5 for r in scored)


def test_score_news_falls_back_to_summary_when_title_blank(monkeypatch):
    seen = []

    def fake(text):
        seen.append(text)
        return 1.0 if text == "from-summary" else -1.0

    monkeypatch.setattr("ai_sema.llm.score_text", fake)
    records = [
        {"title": "from-title", "summary": "ignored"},
        {"title": "   ", "summary": "from-summary"},
        {"summary": "from-summary"},
    ]
    scored = sentiment.score_news(records)
    assert seen == ["from-title", "from-summary", "from-summary"]
    assert scored[0]["sentiment"] == -1.0
    assert scored[1]["sentiment"] == 1.0
    assert scored[2]["sentiment"] == 1.0


def test_score_news_does_not_mutate_input(monkeypatch):
    monkeypatch.setattr("ai_sema.llm.score_text", lambda text: 0.0)
    records = [{"title": "a", "summary": "s"}]
    sentiment.score_news(records)
    assert "sentiment" not in records[0]


def test_aggregate_sentiment_empty_is_zero():
    assert sentiment.aggregate_sentiment([]) == 0.0


def test_aggregate_sentiment_is_mean():
    scored = [{"sentiment": 1.0}, {"sentiment": -1.0}, {"sentiment": 0.5}]
    assert sentiment.aggregate_sentiment(scored) == (1.0 + -1.0 + 0.5) / 3


def test_off_mode_is_deterministic_zero(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "off")
    records = [
        {"title": "anything", "summary": "x"},
        {"title": "", "summary": "y"},
    ]
    scored = sentiment.score_news(records)
    assert all(r["sentiment"] == 0.0 for r in scored)
    assert sentiment.aggregate_sentiment(scored) == 0.0
