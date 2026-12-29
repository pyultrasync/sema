_REMOVED_FIGURES = (
    "est. hold", "6 weeks", "6-week", "Sharpe",
)


def test_format_basket_fast_says_figures_not_reproduced():
    from telegram_bot.formatting import format_basket_fast

    rows = [
        {"ticker": "SPY", "amount": 2500.0, "pct": 62.5, "cluster": "eq", "trail_ret": 0.08, "hold_days": 56},
        {"ticker": "TLT", "amount": 1500.0, "pct": 37.5, "cluster": "bond", "trail_ret": 0.03, "hold_days": 35},
    ]
    reply = format_basket_fast(rows, 4000.0)
    assert "$" in reply
    assert "SPY" in reply and "TLT" in reply
    assert "EXPERIMENTAL" in reply
    assert "C$" not in reply
    lines = reply.splitlines()
    assert "⚠️ Figures: not reproduced in this repository, so no performance or hold figure is shown." in lines
    assert "SPY [eq]  $2,500.00  (62.5%)" in lines
    assert "TLT [bond]  $1,500.00  (37.5%)" in lines
    for removed in _REMOVED_FIGURES:
        assert removed not in reply
    assert format_basket_fast([{**r, "hold_days": None} for r in rows], 4000.0) == reply


def test_format_basket_fast_empty_shows_usage():
    from telegram_bot.formatting import format_basket_fast

    assert "Usage" in format_basket_fast([], 4000.0)


def test_format_canada_basket_renders_and_caveat():
    from telegram_bot.formatting import format_canada_basket

    rows = [
        {"ticker": "XIU", "amount": 6000.0, "pct": 60.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": None},
        {"ticker": "XBB", "amount": 4000.0, "pct": 40.0, "cluster": "bond", "trail_ret": 0.02, "hold_days": None},
    ]
    reply = format_canada_basket(rows, 10000.0)
    assert "$" in reply and "XIU" in reply and "XBB" in reply
    assert "UNVALIDATED" in reply
    assert "C$" not in reply


def test_format_canada_basket_fast_says_figures_not_reproduced():
    from telegram_bot.formatting import format_canada_basket_fast

    rows = [
        {"ticker": "XIU", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": 56},
    ]
    reply = format_canada_basket_fast(rows, 4000.0)
    assert "$" in reply and "UNVALIDATED" in reply
    assert "EXPERIMENTAL" in reply
    lines = reply.splitlines()
    assert "⚠️ Figures: not reproduced in this repository, so no performance or hold figure is shown." in lines
    assert "XIU [eq]  $4,000.00  (100.0%)" in lines
    for removed in _REMOVED_FIGURES:
        assert removed not in reply
    assert format_canada_basket_fast([{**r, "hold_days": None} for r in rows], 4000.0) == reply


def test_format_canada_basket_empty_shows_usage():
    from telegram_bot.formatting import format_canada_basket, format_canada_basket_fast

    assert "Usage" in format_canada_basket([], 4000.0)
    assert "Usage" in format_canada_basket_fast([], 4000.0)


def test_format_basket_fast_n_cap_shows_note():
    from telegram_bot.formatting import format_basket_fast

    rows = [
        {"ticker": "SPY", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.08, "hold_days": 56},
    ]
    reply = format_basket_fast(rows, 4000.0, requested_n=2)
    assert "limited to top 2" in reply


def test_format_canada_basket_n_cap_shows_note():
    from telegram_bot.formatting import format_canada_basket

    rows = [
        {"ticker": "XIU", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": None},
    ]
    reply = format_canada_basket(rows, 4000.0, requested_n=3)
    assert "limited to top 3" in reply


def test_format_canada_basket_fast_n_cap_shows_note():
    from telegram_bot.formatting import format_canada_basket_fast

    rows = [
        {"ticker": "XIU", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": 56},
    ]
    reply = format_canada_basket_fast(rows, 4000.0, requested_n=3)
    assert "limited to top 3" in reply
