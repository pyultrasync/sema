from pathlib import Path

import numpy as np

from ai_sema import predict, win_probability as wp
from telegram_bot.formatting import format_help, format_win_prediction
from tests.test_win_probability import _predictable_series


def _series(n=1400):
    rng = np.random.default_rng(1)
    return list(100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, n)))


def test_predict_ticker_us_via_injected_fetch(monkeypatch):
    closes = _series(1400)
    monkeypatch.setattr(predict, "_fetch_closes", lambda t, lookback_days=2600: closes)
    out = predict.predict_ticker("AAPL")
    assert out["ticker"] == "AAPL" and out["market"] == "us"
    assert len(out["rows"]) == 2
    for r in out["rows"]:
        assert r["p_win"] is None or 0.0 <= r["p_win"] <= 1.0
        assert r["auc"] is None or 0.0 <= r["auc"] <= 1.0


def test_predict_ticker_detects_canada(monkeypatch):
    closes = _series(1200)
    monkeypatch.setattr(predict, "_fetch_closes", lambda t, lookback_days=2600: closes)
    out = predict.predict_ticker("XIU.TO")
    assert out["market"] == "canada"


def test_predict_ticker_short_history(monkeypatch):
    monkeypatch.setattr(predict, "_fetch_closes", lambda t, lookback_days=2600: [100.0] * 100)
    out = predict.predict_ticker("AAPL")
    assert out["n_bars"] == 100
    assert all(r["p_win"] is None for r in out["rows"])


def test_format_win_prediction_no_skill_is_honest():
    report = {
        "ticker": "AAPL", "market": "us", "n_bars": 2000,
        "rows": [
            {"label": "15-30d", "p_win": 0.66, "auc": 0.49, "brier": 0.22, "has_skill": False, "base_rate": 0.64, "n_oos": 500},
            {"label": "30-60d", "p_win": 0.70, "auc": 0.51, "brier": 0.20, "has_skill": False, "base_rate": 0.71, "n_oos": 480},
        ],
    }
    out = format_win_prediction(report)
    assert "AAPL" in out and "P(win) 66%" in out
    assert "no measured edge" in out
    assert "not a forecast" in out.lower() or "NOT a forecast" in out


def test_format_win_prediction_short_history():
    out = format_win_prediction({"ticker": "AAPL", "market": "us", "n_bars": 100, "rows": []})
    assert "not enough price history" in out


def test_format_win_prediction_flags_skill_when_present():
    report = {
        "ticker": "XLE", "market": "us", "n_bars": 2000,
        "rows": [{"label": "15-30d", "p_win": 0.58, "auc": 0.58, "brier": 0.24, "has_skill": True, "base_rate": 0.55, "n_oos": 500}],
    }
    out = format_win_prediction(report)
    assert "measured edge" in out and "AUC 0.58" in out


def _reply_rows(monkeypatch, closes):
    monkeypatch.setattr(predict, "_fetch_closes", lambda t, lookback_days=2600: closes)
    return predict.predict_ticker("AAPL")["rows"]


def test_edge_label_rare_without_a_pattern(monkeypatch):
    # The seeds, drift, volatility and length were fixed before the rule was measured.
    rows = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        closes = list(100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, 1790)))
        rows.extend(_reply_rows(monkeypatch, closes))
    assert len(rows) == 80
    assert all(r["n_oos"] > 0 for r in rows)
    labelled = sum(r["has_skill"] for r in rows)
    high_auc = sum(r["auc"] is not None and r["auc"] >= 0.55 for r in rows)
    assert labelled <= len(rows) // 10
    assert high_auc > len(rows) // 10  # an AUC threshold would have labelled these


def test_planted_pattern_earns_label_at_reply_settings(monkeypatch):
    rows = _reply_rows(monkeypatch, _predictable_series(1790))
    assert [r["has_skill"] for r in rows] == [True, True]


def test_reply_makes_no_extra_model_fits(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    original = LogisticRegression.fit
    count = 0

    def counting_fit(self, *args, **kwargs):
        nonlocal count
        count += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", counting_fit)
    _reply_rows(monkeypatch, _series(1300))
    # 2 horizons x (1 evaluation fold + 1 latest forecast) x 3 calibration folds,
    # the count before the rule.
    assert 0 < count <= 12


def test_high_auc_without_label_is_explained_by_the_up_rate():
    out = format_win_prediction({
        "ticker": "AAPL", "market": "us", "n_bars": 2000,
        "rows": [{"label": "15-30d", "p_win": 0.66, "auc": 0.62, "brier": 0.22, "has_skill": False, "base_rate": 0.64, "n_oos": 500}],
    })
    assert "AUC 0.62" in out and "no measured edge" in out
    assert "0.5" not in out
    assert "right more often than the up-rate known at the time, by more than chance" in out


def test_label_wording_names_the_up_rate_rule_not_an_auc_threshold():
    reply = format_win_prediction({
        "ticker": "AAPL", "market": "us", "n_bars": 2000,
        "rows": [{"label": "15-30d", "p_win": 0.61, "auc": 0.58, "brier": 0.24, "has_skill": True, "base_rate": 0.62, "n_oos": 500}],
    })
    guide = (Path(__file__).resolve().parents[1] / "docs" / "SETUP.md").read_text(encoding="utf-8")
    rule = "right more often than the up-rate known at the time, by more than chance would explain"
    for text in (reply, format_help()):
        assert rule in text
    for text in (reply, format_help(), guide):
        for threshold in ("0.55", "AUC>", "AUC≈", "≈0.5"):
            assert threshold not in text
