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
does this for 17 exchange-traded funds (ETFs) that cover stocks, bonds, commodities and real estate.
It looks at each fund's price over the past 12 months, decides LONG or SHORT, sets the size of the
position, and prints the list. That list is called a trend book.

For example, a gold fund that costs more than it did 12 months ago is LONG, and one that costs less
is SHORT. Sema places no orders.

It is for people who study trend following and want readable Python code they can run and change.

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

Install from this repository as above. The package named `sema` on PyPI is a different project.

```bash
uv run python -m ai_sema trend-book
uv run python -m ai_sema trend-record
```

`trend-book` prints today's book and stores it in the `state/` folder. The month's first book also
goes into a forward record, and `trend-record` shows how the recorded books did, beside DBMF, a
managed futures ETF. The record starts on your first run. A month gets a result only
after you build a book in a later month. A month in which you build no book cannot be added later.

Prices come from Yahoo Finance through `yfinance`, an unofficial client. Yahoo's terms restrict
automated collection and reuse of its data, so read them first, or use your own Sharadar key. This
repository contains no price data.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/sema/raw/main/docs/assets/how-it-works-dark.svg">
    <img src="https://github.com/pyultrasync/sema/raw/main/docs/assets/how-it-works-light.svg" width="940" alt="Three boxes in a row. Prices: daily closes for 17 ETFs from Yahoo Finance via yfinance, or your own data key. Trend book: month-end closes, a 12-month trend that gives LONG or SHORT, sized by risk and capped per fund. Printed result: date and price source, one line per fund with its weight, exposure by asset class.">
  </picture>
</p>

1. **Prices.** Sema reads daily closes, adjusted for dividends, and keeps the last one of each
   completed month.
2. **Direction.** A fund above its price of 12 months ago is LONG. A fund below it is SHORT.
3. **Size.** Funds that move less get larger positions, each at most 20% of the book. The whole book
   is then scaled toward a yearly volatility of 10%, by a factor of at most 2, so a printed weight can
   be above 20%.
4. **Result.** The book is printed with its date and price source.

The code is in [`ai_sema/tsmom.py`](https://github.com/pyultrasync/sema/blob/main/ai_sema/tsmom.py).

## Telegram bot

Sema can also run as a private Telegram bot that answers one chat. It answers these commands:

| Commands | What they show | Data key |
| --- | --- | --- |
| `trend`, `trend-record` | the trend book and its forward record | none |
| `basket` | a budget split over the LONG funds | none |
| `sell` | how much of a holding to sell under the 12-month rule | Sharadar |
| `basket-fast` | experimental: a budget split over ETFs on a 40-day trend | Sharadar |
| `stock-basket` | experimental: a US stock momentum basket, which did not pass our own final evaluation | Sharadar |
| `predict` | unvalidated: the estimated chance that a stock rises | none for US stocks |
| `basket-canada`, `basket-fast-canada` | unvalidated: trend baskets over a Canadian list | EODHD |

No result figures are published for any of these. The bot's `status` reply calls the trend book
VALIDATED: that is the author's research label, not evidence.

Sharadar is a paid service. `track` shows the profit or loss of each basket the bot has handed out,
and needs the Sharadar key for US holdings, the EODHD key for Canadian ones.

The [setup guide](https://github.com/pyultrasync/sema/blob/main/docs/SETUP.md) covers the bot token,
every setting and command, and the scheduled jobs for a Mac.

## Limits

- The positions can add up to twice your capital, and some are short. Following the book would mean
  borrowing, and losses can be larger than what you put in.
- No performance figure is published here. The backtest needs a paid Sharadar key, so you cannot check
  the book's history without one.
- The book uses completed months only, so it does not react to moves within a month.
- Yahoo Finance can fail or return gaps. A fund with missing months is left out of the book. If no
  book can be built, Sema shows the last stored one, or an error if there is none.
- Books, fetched prices, baskets and budgets are stored on your machine in `state/`. Bot messages
  travel through Telegram.
- Keys and tokens belong in `.env`, which git ignores. Never commit that file.
- Run only one bot at a time. A second one breaks it.

## Not investment advice

Sema's output is not a recommendation to buy or sell any security, and says nothing about how a
strategy will perform. Any decision you make with it, and any loss, is your own.

## Help

[Open an issue](https://github.com/pyultrasync/sema/issues). To report a vulnerability, use
[private reporting](https://github.com/pyultrasync/sema/security/advisories/new), not a public issue.
Run the tests with `uv run pytest -q`; they need no key.

## Licence

[Apache-2.0](https://github.com/pyultrasync/sema/blob/main/LICENSE)
