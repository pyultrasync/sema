"""Hermetic tests for the one-line HTTP-status refusal of the SHARADAR/SEP bulk export.

Every network call goes through one fake per seam: universe._fetch_table and
sharadar_export._http_get. Every snapshot is written under tmp_path.
"""
import io
import urllib.error
from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import month_end_returns, month_end_universe, sharadar_export, universe
from ai_sema.cli import cli

KEY = "sekrit-key-123"
TODAY = date(2026, 10, 1)
FORBIDDEN = b"Forbidden\n  you lack\r\naccess\n"
LISTINGS = pd.DataFrame(
    [
        ("NA", "Domestic Common Stock", "Technology", "N", "1998-04-30"),
        ("AAA", "Domestic Common Stock Primary Class", "Industrials", "N", "1998-04-30"),
    ],
    columns=list(month_end_universe.LISTING_COLUMNS),
)


def _paged(table, /, **params):
    if table == month_end_universe.TICKERS_TABLE:
        return LISTINGS.copy()
    raise AssertionError(f"unexpected table {table}")


def _no_sleep(seconds):
    raise AssertionError("export polling slept")


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, KEY)
    monkeypatch.setattr(universe, "_fetch_table", _paged)
    monkeypatch.setattr(sharadar_export, "_sleep", _no_sleep)
    monkeypatch.setattr(month_end_returns, "_today", lambda: TODAY)
    return monkeypatch


def raiser(status, body=None, fp=None):
    """A fake _http_get(url) that records the url and raises HTTPError with the given status."""
    urls = []

    def fake(url):
        urls.append(url)
        raise urllib.error.HTTPError(url, status, "Forbidden", None, fp if fp is not None else io.BytesIO(body))

    fake.urls = urls
    return fake


def _rebuild(root):
    return CliRunner().invoke(cli, ["month-end-rebuild", "--month-end", "2026-09-30", "--store-root", str(root)])


def _fetch_refusal():
    with pytest.raises(RuntimeError) as info:
        sharadar_export.fetch_window(date(2024, 1, 1), date(2024, 12, 31))
    return info.value


def test_http_error_refusal_is_one_line_with_status_and_reply(env, tmp_path):
    env.setattr(sharadar_export, "_http_get", raiser(403, FORBIDDEN))
    result = _rebuild(tmp_path)
    assert result.exit_code == 2
    lines = result.output.splitlines()
    assert len(lines) == 1
    assert "HTTP 403" in lines[0]
    assert "Forbidden you lack access" in lines[0]


def test_universe_snapshot_carries_detail(env, tmp_path):
    env.setattr(sharadar_export, "_http_get", raiser(403, FORBIDDEN))
    result = CliRunner().invoke(cli, ["universe-snapshot", "--store-root", str(tmp_path)])
    lines = result.output.splitlines()
    assert len(lines) == 1
    assert "HTTP 403: Forbidden you lack access" in lines[0]


def test_reply_capped(env, tmp_path):
    cap = sharadar_export.REPLY_MAX_CHARS
    env.setattr(sharadar_export, "_http_get", raiser(403, b"x" * (cap + 50)))
    assert str(_fetch_refusal()) == "SHARADAR/SEP export HTTP 403: " + "x" * cap
    env.setattr(sharadar_export, "_http_get", raiser(403, b"x" * (cap + 50)))
    result = _rebuild(tmp_path)
    assert len(result.output.splitlines()) == 1
    assert "x" * (cap + 1) not in result.output


def test_key_redacted_everywhere(env, tmp_path):
    body = b"bad api_key=" + KEY.encode() + b"\n"
    fake = raiser(403, body)
    env.setattr(sharadar_export, "_http_get", fake)
    exc = _fetch_refusal()
    assert KEY in fake.urls[0]
    assert KEY not in str(exc)
    assert sharadar_export.REDACTED in str(exc)
    assert exc.__cause__ is None
    assert exc.__suppress_context__ is True
    env.setattr(sharadar_export, "_http_get", raiser(403, body))
    result = _rebuild(tmp_path)
    assert KEY not in result.output
    assert KEY not in result.stderr


class _Unreadable:
    def read(self, *args):
        raise OSError("connection reset")

    def close(self):
        pass


def test_unreadable_body_is_status_only(env):
    env.setattr(sharadar_export, "_http_get", raiser(502, fp=_Unreadable()))
    assert str(_fetch_refusal()) == "SHARADAR/SEP export HTTP 502"


def test_non_utf8_body_is_decode_safe(env):
    env.setattr(sharadar_export, "_http_get", raiser(403, b"\xff\xfe bad\nreply"))
    message = str(_fetch_refusal())
    assert message.startswith("SHARADAR/SEP export HTTP 403: ")
    assert "bad reply" in message
    assert "\n" not in message


def test_transport_error_unchanged(env):
    def timed_out(url):
        raise urllib.error.URLError("timed out")

    env.setattr(sharadar_export, "_http_get", timed_out)
    with pytest.raises(urllib.error.URLError) as info:
        sharadar_export.fetch_window(date(2024, 1, 1), date(2024, 12, 31))
    assert not isinstance(info.value, RuntimeError)
