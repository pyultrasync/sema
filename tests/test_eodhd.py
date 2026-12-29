from __future__ import annotations

import io
import json

import pytest

from ai_sema import eodhd


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _patch_urlopen(monkeypatch, payload):
    captured = {}

    def fake_urlopen(url, timeout=None):
        captured["url"] = url
        captured["timeout"] = timeout
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(eodhd.urllib.request, "urlopen", fake_urlopen)
    return captured


def test_fetch_eod_closes_parses_adjusted_close(monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test-key")
    payload = [
        {"date": "2026-01-31", "close": 50.0, "adjusted_close": 49.5, "volume": 100},
        {"date": "2026-02-28", "close": 51.0, "adjusted_close": 50.5, "volume": 120},
    ]
    captured = _patch_urlopen(monkeypatch, payload)
    out = eodhd.fetch_eod_closes("XIU.TO", "2026-01-01", "2026-03-01", period="m")
    assert out == [("2026-01-31", 49.5), ("2026-02-28", 50.5)]
    assert "XIU.TO" in captured["url"] and "period=m" in captured["url"]
    assert "api_token=test-key" in captured["url"]


def test_fetch_eod_closes_skips_null_and_nonpositive(monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test-key")
    payload = [
        {"date": "2026-01-31", "adjusted_close": None},
        {"date": "2026-02-28", "adjusted_close": 0.0},
        {"date": "2026-03-31", "adjusted_close": -1.0},
        {"date": "2026-04-30", "adjusted_close": 42.0},
    ]
    _patch_urlopen(monkeypatch, payload)
    out = eodhd.fetch_eod_closes("XBB.TO", "2026-01-01", "2026-05-01")
    assert out == [("2026-04-30", 42.0)]


def test_fetch_eod_closes_sorts_ascending(monkeypatch):
    monkeypatch.setenv("EODHD_API_KEY", "test-key")
    payload = [
        {"date": "2026-03-31", "adjusted_close": 3.0},
        {"date": "2026-01-31", "adjusted_close": 1.0},
        {"date": "2026-02-28", "adjusted_close": 2.0},
    ]
    _patch_urlopen(monkeypatch, payload)
    out = eodhd.fetch_eod_closes("IVV.US", "2026-01-01", "2026-04-01")
    assert [d for d, _ in out] == ["2026-01-31", "2026-02-28", "2026-03-31"]


def test_fetch_eod_closes_missing_key_raises(monkeypatch):
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EODHD_API_KEY"):
        eodhd.fetch_eod_closes("XIU.TO", "2026-01-01", "2026-03-01")
