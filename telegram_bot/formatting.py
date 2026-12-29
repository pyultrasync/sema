"""Presentation layer: render the bot's Telegram replies as text.

Kept separate from `__main__` so the formatting is unit-testable without
starting the bot or touching the network.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ai_sema.advice_line import end_with_not_advice


CURRENCY_SYMBOL = "$"
CURRENCY_CODE = "USD"


def _figures_line() -> str:
    """The one line saying that no performance figure is published for the trend book."""
    from ai_sema.tsmom import TREND_FIGURES_NOTE

    return f"Figures: {TREND_FIGURES_NOTE}."


def format_tsmom_book(book: Mapping[str, float], source: str | None = None) -> str:
    """Render today's vol-targeted cross-asset TSMOM diversifier book.

    One line per position, sorted by descending absolute weight (ties broken
    by ticker ascending). Pure: no network, deterministic for a given input.
    """
    if not book:
        return "No trend book available — no usable price data for the cross-asset TSMOM diversifier."
    from ai_sema.tsmom import ETF_CLUSTER

    positions = sorted(book.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    expo: dict[str, float] = {}
    for tk, w in book.items():
        cls = ETF_CLUSTER.get(tk, "?")
        expo[cls] = expo.get(cls, 0.0) + w
    longs = sum(1 for w in book.values() if w > 0)
    shorts = sum(1 for w in book.values() if w < 0)
    if shorts == 0:
        regime = "broad uptrend — net long every asset class"
    elif longs == 0:
        regime = "broad downtrend — net short every asset class"
    else:
        regime = f"mixed — {longs} long / {shorts} short"
    lines = [
        f"\U0001F4C8 Cross-asset trend (TSMOM) diversifier — {len(positions)} positions",
        _figures_line(),
        f"Regime: {regime}",
        "Exposure by class: " + ", ".join(f"{c} {expo[c] * 100:+.0f}%" for c in sorted(expo)),
        "",
    ]
    for ticker, weight in positions:
        side = "LONG" if weight >= 0 else "SHORT"
        lines.append(f"{side} {ticker} [{ETF_CLUSTER.get(ticker, '?')}]  {weight * 100:+.2f}%")
    lines.append("")
    lines.append("Diversifier sleeve — size to your own risk; not a stock picker.")
    return end_with_not_advice("\n".join(lines))


def format_book_date(record) -> str:
    """The line above a trend or basket reply: the stored book's date and price source,
    plus the ETFs a keyless book had no usable prices for."""
    from ai_sema.tsmom import KEYLESS_PRICE_SOURCE, TSMOM_ETFS

    if record.stale:
        line = (
            f"⚠️ Today's trend book could not be built. This is the stored book from "
            f"{record.date.isoformat()} (prices: {record.source})."
        )
    else:
        line = f"Trend book of {record.date.isoformat()} (prices: {record.source})"
    missing = [etf for etf in TSMOM_ETFS if etf not in record.book]
    if record.source == KEYLESS_PRICE_SOURCE and missing:
        line += f"\nLeft out, no usable {record.source} prices: {', '.join(missing)}"
    return line


def _side(weight: float) -> str:
    return "long" if weight > 0 else "short" if weight < 0 else "not held"


def format_side_changes(entries: Sequence[Mapping], entry: Mapping) -> list[str]:
    """The ETFs whose side differs from the latest recorded book of an earlier month, as message
    lines ending with a blank one; [] when no earlier book is recorded."""
    month = entry["date"][:7]
    earlier = [e for e in entries if e["date"][:7] < month]
    if not earlier:
        return []
    previous = max(earlier, key=lambda e: e["date"])
    since = previous["date"][:7]
    old, new = previous["weights"], entry["weights"]
    sides = [(t, _side(old.get(t, 0)), _side(new.get(t, 0))) for t in sorted({*old, *new})]
    changed = [f"{t}: {was} → {now}" for t, was, now in sides if was != now]
    if not changed:
        return [f"No position changed side since the {since} book.", ""]
    return [f"Side changes since the {since} book:", *changed, ""]


def format_trend_reply(record) -> str:
    """The whole trend reply for a stored book, shared by the bot and the trend-book command."""
    return f"{format_book_date(record)}\n{format_tsmom_book(record.book, record.source)}"


def format_help() -> str:
    """The bot's command menu — only validated outputs are surfaced."""
    return (
        "\U0001F916 ai-sema bot — commands\n"
        "• trend — today's validated cross-asset trend diversifier book (the high-quality output)\n"
        "• trend-record — the recorded trend book's live forward record, month by month beside DBMF "
        "(not a backtest)\n"
        f"• basket <{CURRENCY_CODE} budget> [n] — split a budget across the trend diversifier's long legs "
        "(e.g. 'basket 10000 10')\n"
        f"• basket-fast <{CURRENCY_CODE} budget> [n] — EXPERIMENTAL faster (40-day) trend tilt, "
        "figures not reproduced (e.g. 'basket-fast 4000')\n"
        f"• basket-canada <{CURRENCY_CODE} budget> [n] — UNVALIDATED monthly trend basket over your "
        "canada.json list (EODHD data, loaded each run; e.g. 'basket-canada 4000')\n"
        f"• basket-fast-canada <{CURRENCY_CODE} budget> [n] — UNVALIDATED 40-day Canada tilt, "
        "figures not reproduced (e.g. 'basket-fast-canada 4000')\n"
        "• stock-basket — EXPERIMENTAL daily US stock momentum basket, read from the stored artifact "
        "(shown only when fresh; not the validated edge)\n"
        "• sell <shares> <ticker> … — graded sell % per holding from the 12-month trend "
        "(e.g. 'sell 100 SPY 50 TLT')\n"
        "• predict <ticker> — calibrated P(win) over 15-30d & 30-60d for a US or Canada "
        "(e.g. XIU.TO) name; 'measured edge' means its past out-of-sample forecasts were right "
        "more often than the up-rate known at the time, by more than chance would explain "
        "(e.g. 'predict AAPL')\n"
        "• track — live P&L of every basket this bot has handed out (auto-recorded at entry); "
        "untrack <id> removes one\n"
        "• status — what's validated vs not, and the research state\n"
        "• help — this menu\n"
        "\nPer-stock 'signals'/rankings were removed as misleading. "
        "'predict' is the honest replacement: it reports P(win) AND whether the model has any "
        "measured edge on that name — usually it does not, and it says so."
    )


def format_track(marks: list[dict]) -> str:
    """Render the live P&L of every tracked basket, oldest first, plus a grand total."""
    if not marks:
        return (
            "\U0001F4D2 No tracked baskets yet. Run 'basket', 'basket-fast', or a Canada "
            "basket — each one is recorded automatically and shows up here with live P&L."
        )
    lines = [f"\U0001F4D2 Tracked baskets ({len(marks)})", ""]
    grand_pnl = 0.0
    grand_cost = 0.0
    for m in marks:
        grand_pnl += m["pnl"]
        grand_cost += m["total_cost"]
        sign = "\U0001F7E2" if m["pnl"] >= 0 else "\U0001F534"
        lines.append(
            f"#{m['id']} {m['kind']} · {CURRENCY_SYMBOL}{m['total_cost']:,.0f} · "
            f"since {m['entry_date']} ({m['days']}d)"
        )
        if m.get("pending"):
            lines.append("   pending first close after entry — check back after the market closes")
            lines.append("")
            continue
        lines.append(
            f"   {sign} now {CURRENCY_SYMBOL}{m['total_now']:,.2f} · "
            f"P&L {m['pnl']:+,.2f} ({m['pct']:+.2%})"
        )
        scored = [r for r in m["rows"] if r["ret"] is not None]
        if scored:
            best, worst = scored[0], scored[-1]
            lines.append(
                f"   best {best['ticker']} {best['ret']:+.1%} · worst {worst['ticker']} {worst['ret']:+.1%}"
            )
        if m["missing"]:
            lines.append(f"   ⚠️ no price data (carried at cost): {', '.join(m['missing'])}")
        lines.append("")
    lines.append(
        f"Total P&L: {grand_pnl:+,.2f} on {CURRENCY_SYMBOL}{grand_cost:,.0f} deployed"
        + (f" ({grand_pnl / grand_cost:+.2%})" if grand_cost else "")
    )
    lines.append("(adjusted closes, no fees/FX · 'untrack <id>' to remove a basket)")
    return "\n".join(lines)


def format_win_prediction(report: dict) -> str:
    """Render the calibrated win-probability report for one ticker, honest about skill."""
    ticker = report.get("ticker", "?")
    market = report.get("market", "us")
    rows = report.get("rows", [])
    if report.get("n_bars", 0) < 800:
        return (
            f"\U0001F52E {ticker}: not enough price history for a calibrated win-probability "
            "(need ~3y+ of daily closes). For Canada use the exchange suffix, e.g. XIU.TO."
        )
    flag = "\U0001F1E8\U0001F1E6" if market == "canada" else "\U0001F1FA\U0001F1F8"
    lines = [
        f"\U0001F52E Win-probability — {ticker} {flag}",
        "P(win) = P(price higher after the horizon); walk-forward, Platt-calibrated.",
        "",
    ]
    any_skill = False
    for r in rows:
        if r.get("p_win") is None:
            lines.append(f"{r['label']:>7}: insufficient history")
            continue
        skill = bool(r.get("has_skill"))
        any_skill = any_skill or skill
        auc = r.get("auc")
        base = r.get("base_rate")
        tag = "✅ measured edge" if skill else "⚠️ no measured edge"
        auc_s = f"AUC {auc:.2f}" if auc is not None else "AUC n/a"
        base_s = f"base {base:.0%}" if base is not None else "base n/a"
        lines.append(f"{r['label']:>7}: P(win) {r['p_win']:.0%}   [{tag} · {auc_s} · {base_s}]")
    lines.append("")
    if any_skill:
        lines.append(
            "✅ marks a horizon whose past out-of-sample forecasts were right more often than "
            "the up-rate known at the time, by more than chance would explain; a horizon "
            "without it did not show that. Size to your own risk."
        )
    else:
        lines.append(
            "⚠️ No measured edge on this name: past out-of-sample forecasts were not shown to "
            "be right more often than the up-rate known at the time, by more than chance would "
            "explain (or there were too few separate windows to judge). Treat P(win) as "
            "background, NOT a forecast."
        )
    text = "\n".join(lines)
    if any(r.get("p_win") is not None for r in rows):
        return end_with_not_advice(text)
    return text


def format_basket(
    alloc: Mapping[str, float], budget: float, requested_n=None, total_longs=None,
    source: str | None = None,
) -> str:
    """Render a budget→basket allocation (USD per holding, summing to budget)."""
    if not alloc:
        return (
            "No basket available — the trend diversifier has no long positions right now "
            f"(or the budget was zero). Usage: basket <{CURRENCY_CODE} budget> [n]."
        )
    from ai_sema.tsmom import ETF_CLUSTER

    label = "Trend basket"
    total = sum(alloc.values())
    lines = [
        f"\U0001F9FA {label} — {CURRENCY_SYMBOL}{budget:,.0f} across {len(alloc)} positions",
        _figures_line(),
        "",
    ]
    for tk, amt in sorted(alloc.items(), key=lambda kv: (-kv[1], kv[0])):
        pct = (amt / total * 100.0) if total else 0.0
        lines.append(f"{tk} [{ETF_CLUSTER.get(tk, '?')}]  {CURRENCY_SYMBOL}{amt:,.2f}  ({pct:.1f}%)")
    lines.append("")
    lines.append(f"Total: {CURRENCY_SYMBOL}{total:,.2f}")
    if requested_n is not None and total_longs is not None and requested_n < total_longs:
        lines.append(
            f"Note: you capped at {requested_n}; the full {total_longs}-position basket is more "
            "diversified — the edge comes from breadth, so concentrating raises single-name risk."
        )
    lines.append("Diversifier sleeve — size to your own risk; not stock-picking.")
    return end_with_not_advice("\n".join(lines))


def format_basket_fast(
    rows, budget: float, requested_n=None, total_longs=None
) -> str:
    """Render the EXPERIMENTAL faster (40-day) trend-tilt basket.

    `rows` are dicts from tsmom_fast.fast_basket_rows: ticker, amount, pct, cluster, trail_ret,
    hold_days. The reply states that the tilt's figures are not reproduced; a row's `hold_days`
    is not rendered.
    """
    if not rows:
        return (
            "No fast basket available — the 40-day trend tilt has no long positions right now "
            f"(or the budget was zero). Usage: basket-fast <{CURRENCY_CODE} budget> [n]."
        )
    from ai_sema.tsmom_fast import FAST_FIGURES_NOTE

    total = sum(r["amount"] for r in rows)
    lines = [
        f"⚡ EXPERIMENTAL fast basket (40-day trend tilt) — {CURRENCY_SYMBOL}{budget:,.0f} "
        f"across {len(rows)} positions",
        f"⚠️ Figures: {FAST_FIGURES_NOTE}.",
        "",
    ]
    for r in rows:
        lines.append(
            f"{r['ticker']} [{r['cluster']}]  {CURRENCY_SYMBOL}{r['amount']:,.2f}  ({r['pct']:.1f}%)"
        )
    lines.append("")
    lines.append(f"Total: {CURRENCY_SYMBOL}{total:,.2f}")
    if requested_n is not None:
        lines.append(
            f"Note: limited to top {requested_n} positions — breadth is where the (small) edge "
            "comes from; concentrating raises single-name risk."
        )
    lines.append("")
    lines.append(
        "⚠️ EXPERIMENTAL — this is diversified-beta + slow trend, NOT a validated fast-timing "
        "edge: the market-neutral timing test fails out-of-sample. Size to your own risk; not "
        "stock-picking."
    )
    return end_with_not_advice("\n".join(lines))


_CANADA_CAVEAT = (
    "⚠️ UNVALIDATED universe — the same trend construction applied to your canada.json list. "
    "There is NO backtest for these names. Data: EODHD. Size to your own risk; not stock-picking."
)


def format_canada_basket(rows, budget: float, requested_n=None) -> str:
    """Render the monthly Canada trend basket (canada.json via EODHD). Honest: unvalidated."""
    if not rows:
        return (
            "No Canada basket available — the trend book has no long positions right now, the "
            f"budget was zero, or canada.json is empty. Usage: basket-canada <{CURRENCY_CODE} budget> [n]."
        )
    total = sum(r["amount"] for r in rows)
    lines = [
        f"\U0001F341 Canada trend basket (monthly) — {CURRENCY_SYMBOL}{budget:,.0f} across {len(rows)} positions",
        "",
    ]
    for r in rows:
        lines.append(
            f"{r['ticker']} [{r['cluster']}]  {CURRENCY_SYMBOL}{r['amount']:,.2f}  ({r['pct']:.1f}%)"
        )
    lines.append("")
    lines.append(f"Total: {CURRENCY_SYMBOL}{total:,.2f}")
    if requested_n is not None:
        lines.append(f"Note: limited to top {requested_n} positions.")
    lines.append("")
    lines.append(_CANADA_CAVEAT)
    return end_with_not_advice("\n".join(lines))


def format_canada_basket_fast(rows, budget: float, requested_n=None) -> str:
    """Render the fast (40-day) Canada trend basket, stating that the tilt's figures are not reproduced."""
    if not rows:
        return (
            "No Canada fast basket available — the 40-day trend book has no long positions right "
            f"now, the budget was zero, or canada.json is empty. Usage: basket-fast-canada <{CURRENCY_CODE} budget> [n]."
        )
    from ai_sema.tsmom_fast import FAST_FIGURES_NOTE

    total = sum(r["amount"] for r in rows)
    lines = [
        f"⚡\U0001F341 EXPERIMENTAL Canada fast basket (40-day trend tilt) — "
        f"{CURRENCY_SYMBOL}{budget:,.0f} across {len(rows)} positions",
        f"⚠️ Figures: {FAST_FIGURES_NOTE}.",
        "",
    ]
    for r in rows:
        lines.append(
            f"{r['ticker']} [{r['cluster']}]  {CURRENCY_SYMBOL}{r['amount']:,.2f}  ({r['pct']:.1f}%)"
        )
    lines.append("")
    lines.append(f"Total: {CURRENCY_SYMBOL}{total:,.2f}")
    if requested_n is not None:
        lines.append(f"Note: limited to top {requested_n} positions.")
    lines.append("")
    lines.append(_CANADA_CAVEAT)
    return end_with_not_advice("\n".join(lines))


def format_sell(advice) -> str:
    """Render graded sell guidance per holding from the 12-month trend rule."""
    if not advice:
        return "Usage: sell <shares> <ticker> …  — e.g. 'sell 100 SPY 50 TLT 200 AAPL'"
    lines = ["\U0001F4C9 Sell guidance — 12-month trend rule"]
    for a in advice:
        if not a.get("ok"):
            lines.append(f"{a['ticker']} ({a.get('shares', 0)} sh): no usable price history.")
            continue
        r = a["trend"]
        trend_read = f"uptrend +{r * 100:.0f}%" if r >= 0 else f"downtrend {r * 100:.0f}%"
        lines.append(
            f"{a['ticker']} ({a['shares']} sh): SELL {a['sell_pct']:.0f}% "
            f"(~{a['shares_to_sell']} sh) — {trend_read}"
        )
    lines.append("")
    lines.append("⚠️ Trend-following rule, NOT validated per-name alpha. 0% = hold, 100% = sell all.")
    text = "\n".join(lines)
    if any(a.get("ok") for a in advice):
        return end_with_not_advice(text)
    return text


def format_status() -> str:
    """Honest, concise research state of the bot's models."""
    from ai_sema.owner_value_contract import (
        EXPERIMENTAL,
        UNVALIDATED,
        VALIDATED,
        format_owner_value_status,
        render_label,
    )
    from ai_sema.tsmom import TREND_FIGURES_NOTE

    return (
        "\U0001F4CA ai-sema — research status\n"
        f"✅ {render_label(VALIDATED)}: cross-asset trend (TSMOM) book; {TREND_FIGURES_NOTE}. Use: 'trend'.\n"
        "⚠️ NOT validated (removed from the bot): per-stock signals, relative-strength ranking, "
        "and 'orders'.\n"
        f"\U0001F9EA {render_label(EXPERIMENTAL)}: 'basket-fast' — a faster (40-day) trend tilt over 41 liquid ETFs. "
        "Honest framing: diversified beta + slow trend, NOT a fast-timing edge "
        "(market-neutral timing fails out-of-sample).\n"
        f"\U0001F341 {render_label(UNVALIDATED)}: 'basket-canada' / 'basket-fast-canada' — the trend construction over "
        "your canada.json list (TSX+US ETFs via EODHD, reloaded each run). No backtest "
        "for this universe.\n"
        "Send 'trend' for today's book, 'help' for the menu.\n"
        f"{format_owner_value_status()}"
    )
