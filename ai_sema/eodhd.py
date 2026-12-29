"""EODHD provider boundary — the ONLY function that talks to eodhd.com.

Mirrors ai_sema/universe.py discipline: a single I/O function, the API key read from
the environment (clear error naming the var when unset), and no network at import time
so importing this module (and monkeypatching the boundary in tests) never needs the key.
Uses the stdlib (urllib + json) only — no new dependency. Serves the Canadian/US ETF
universe in canada.json, which Sharadar does not cover.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

EODHD_API_KEY_ENV = "EODHD_API_KEY"
_BASE_URL = "https://eodhd.com/api/eod"


def fetch_eod_closes(
    symbol: str,
    start: str,
    end: str,
    period: str = "d",
    timeout: float = 30.0,
) -> list[tuple[str, float]]:
    """Return ``[(date, adjusted_close)]`` ascending for one EODHD ``symbol`` (e.g.
    ``XIU.TO`` / ``IVV.US``) over ``[start, end]`` (YYYY-MM-DD). ``period`` is ``d``/``w``/``m``.

    ``adjusted_close`` is used (adjusted for splits AND dividends), matching Sharadar's
    ``closeadj``. Rows with a null/non-positive adjusted close are skipped. Reads the API
    key from ``EODHD_API_KEY`` and raises a clear RuntimeError when it is unset. The sole
    network access in the module; determinism + point-in-time discipline mirror universe.py.
    """
    api_key = os.environ.get(EODHD_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"No EODHD API key found; set {EODHD_API_KEY_ENV} in the environment (.env)."
        )
    query = urllib.parse.urlencode(
        {"api_token": api_key, "fmt": "json", "from": start, "to": end, "period": period}
    )
    url = f"{_BASE_URL}/{urllib.parse.quote(symbol)}?{query}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))

    out: list[tuple[str, float]] = []
    for row in payload:
        date = row.get("date")
        adj = row.get("adjusted_close")
        if date is None or adj is None:
            continue
        try:
            value = float(adj)
        except (TypeError, ValueError):
            continue
        if value > 0:
            out.append((str(date), value))
    out.sort(key=lambda dv: dv[0])
    return out
