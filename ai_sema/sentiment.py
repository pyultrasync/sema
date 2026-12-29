"""Per-record news sentiment scoring and mean aggregation.

Composes the LLM scoring backend (``ai_sema.llm.score_text``) over the news
records produced by ``ai_sema.news.fetch_news`` (dicts with keys ``title``,
``summary``, ``published_ts``, ``source``, ``link``). Scoring is sequential and
order-preserving; backend selection, provider I/O, batching, and fetching are
NOT done here. ``score_text`` is called via the module attribute so the backend
(including ``SEMA_LLM_BACKEND=off`` determinism) is owned entirely by
``ai_sema.llm``.
"""
from __future__ import annotations

from ai_sema import llm


def score_news(records: list[dict]) -> list[dict]:
    """Return each record augmented with a ``"sentiment"`` float.

    For each record ``score_text`` is called on the title; when the title is
    missing or blank after ``str.strip()`` it falls back to the summary. Input
    order is preserved and each record is shallow-copied so the caller's list is
    not mutated.
    """
    scored: list[dict] = []
    for record in records:
        title = (record.get("title") or "").strip()
        text = title if title else (record.get("summary") or "")
        augmented = dict(record)
        augmented["sentiment"] = float(llm.score_text(text))
        scored.append(augmented)
    return scored


def aggregate_sentiment(scored: list[dict]) -> float:
    """Return the arithmetic mean of ``"sentiment"`` values; 0.0 if empty."""
    if not scored:
        return 0.0
    return sum(record["sentiment"] for record in scored) / len(scored)
