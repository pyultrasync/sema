<p align="center">
  <img src="https://github.com/pyultrasync/sema/raw/main/docs/assets/sema.svg" width="128" height="128" alt="Sema logo: a green tile with a rising trend line and an orange dot">
</p>

<h1 align="center">Sema</h1>

<p align="center">
  <strong>Research software that builds a monthly trend-following book over 17 US ETFs and prints it.</strong>
</p>

<p align="center">
  <a href="https://github.com/pyultrasync/sema/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
</p>

**Research software, not investment advice. It makes no performance claim.**

Trend following means holding what has been rising and betting against what has been falling. Sema
decides LONG or SHORT for 17 exchange-traded funds (ETFs) that cover stocks, bonds, commodities and
real estate, sets the size of each position, and prints the list. That list is called a trend book.

For example, a gold fund that costs more than it did 12 months ago is LONG, and one that costs less
is SHORT. Sema places no orders.

It is for people who study trend following and want readable code to run and change. One command prints a
book with no account and no key.

## Example

You need macOS or Linux, git, [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. This builds a book from
made-up prices, with no key and no price download:

```bash
git clone https://github.com/pyultrasync/sema.git
cd sema
uv sync --locked
uv run python scripts/sample_book.py
```

It prints:

```text
Trend book of 2026-12-01 (prices: made-up prices, fixed seed)
📈 Cross-asset trend (TSMOM) diversifier — 17 positions
Figures: no performance figure is published in this repository.
Regime: mixed — 15 long / 2 short
Exposure by class: bond +41%, cmdty +14%, eq +49%, reit +11%

LONG SPY [eq]  +20.62%
LONG QQQ [eq]  +18.42%
LONG EFA [eq]  +14.46%
SHORT IWM [eq]  -12.83%
LONG IEF [bond]  +10.04%
LONG TLT [bond]  +9.85%
LONG EEM [eq]  +8.78%
LONG SHY [bond]  +8.60%
LONG LQD [bond]  +7.65%
LONG VNQ [reit]  +6.01%
LONG DBA [cmdty]  +5.69%
SHORT USO [cmdty]  -5.36%
LONG SLV [cmdty]  +5.12%
LONG HYG [bond]  +5.05%
LONG IYR [reit]  +4.64%
LONG GLD [cmdty]  +4.63%
LONG DBC [cmdty]  +4.28%

Diversifier sleeve — size to your own risk; not a stock picker.
This is research output, not investment advice, and nothing is traded for you.
```

A weight is a percentage of your capital: positive for LONG, negative for SHORT.

## Run it on real prices

The package named `sema` on PyPI is a different project. Use the clone from above:

```bash
uv run python -m ai_sema trend-book
uv run python -m ai_sema trend-record
```

`trend-book` prints today's book and stores it in the `state/` folder. `trend-record` shows how your
recorded monthly books did, beside DBMF, a managed futures ETF. The record starts on your first run,
and a month gets a result once you build a book in a later month. A missed month cannot be added later.

Prices come from Yahoo Finance through `yfinance`, an unofficial client. Yahoo's terms restrict
automated collection and reuse of its data, so read them, or use your own Sharadar
key, a paid service. This repository contains no price data.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/sema/raw/main/docs/assets/how-it-works-dark.svg">
    <img src="https://github.com/pyultrasync/sema/raw/main/docs/assets/how-it-works-light.svg" width="940" alt="Prices become a trend book, which is printed">
  </picture>
</p>

1. **Prices.** Sema reads daily closes, adjusted for dividends, and keeps the last one of each
   completed month.
2. **Direction.** A fund above its price of 12 months ago is LONG. A fund below it is SHORT.
3. **Size.** Funds that move less get larger positions, each at most 20% of the book. The book is then
   scaled toward a yearly volatility of 10%, by a factor of at most 2, so a weight can pass 20%.

The code is in [`ai_sema/tsmom.py`](https://github.com/pyultrasync/sema/blob/main/ai_sema/tsmom.py).

## Telegram bot

Sema can also run as a private Telegram bot that answers one chat. Some commands are experimental or unvalidated, and some need a
paid data key. The bot's `status` reply calls the trend book VALIDATED: that is the author's research
label, not evidence. The [setup guide](https://github.com/pyultrasync/sema/blob/main/docs/SETUP.md) covers
[every command](https://github.com/pyultrasync/sema/blob/main/docs/SETUP.md#5-bot-commands).

## Risks

- The positions can add up to twice your capital, and some are short. Following the book would mean
  borrowing, and losses can be larger than what you put in.
- Keys and tokens belong in `.env`, which git ignores. Never commit that file.

Sema's output is not a recommendation to buy or sell any security. Any decision, and any loss, is your own.

## Where it can improve

- **Backtest.** It needs a paid Sharadar key, so you cannot check the book's history without one.
- **Free prices.** Yahoo Finance can fail or return gaps. A fund with missing months is left out.

A free price source whose terms allow this use would help with both.

By design, the book ignores moves within a month. Books, fetched prices and budgets are stored on your
machine in `state/`.

## Help

[Open an issue](https://github.com/pyultrasync/sema/issues). To report a vulnerability, use
[private reporting](https://github.com/pyultrasync/sema/security/advisories/new), not a public issue.

## Licence

[Apache-2.0](https://github.com/pyultrasync/sema/blob/main/LICENSE)
