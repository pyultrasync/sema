import pytest
from ai_sema import llm


def _never_called(*a, **k):
    raise AssertionError("_invoke_provider boundary was called unexpectedly")


def test_off_returns_zero_no_mock_env_set(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "off")
    monkeypatch.setattr(llm, "_invoke_provider", _never_called)
    assert llm.score_text("anything") == 0.0


def test_off_returns_zero_no_mock_env_absent(monkeypatch):
    monkeypatch.delenv("SEMA_LLM_BACKEND", raising=False)
    monkeypatch.setattr(llm, "_invoke_provider", _never_called)
    assert llm.score_text("anything") == 0.0


def test_cli_backend_parses_and_returns_float_in_range(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: "0.42")
    result = llm.score_text("good news")
    assert -1.0 <= result <= 1.0
    assert abs(result - 0.42) < 1e-9


def test_bedrock_backend_parses(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "bedrock")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: "-0.7")
    result = llm.score_text("bad news")
    assert -1.0 <= result <= 1.0
    assert abs(result - (-0.7)) < 1e-9


def test_clamp_out_of_range_high(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: "5")
    assert llm.score_text("x") == 1.0


def test_clamp_out_of_range_low(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: "-9.9")
    assert llm.score_text("x") == -1.0


def test_garbage_output_is_fail_neutral(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: "the market looks bullish")
    assert llm.score_text("x") == 0.0


def test_boundary_raises_is_fail_neutral(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: (_ for _ in ()).throw(RuntimeError("oops")))
    assert llm.score_text("x") == 0.0


def test_embedded_number_extracted(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    monkeypatch.setattr(llm, "_invoke_provider", lambda backend, text: "score: 0.3 (confident)")
    result = llm.score_text("x")
    assert abs(result - 0.3) < 1e-9


def test_unknown_backend_falls_back_to_off(monkeypatch):
    monkeypatch.setenv("SEMA_LLM_BACKEND", "banana")
    monkeypatch.setattr(llm, "_invoke_provider", _never_called)
    assert llm.score_text("x") == 0.0
