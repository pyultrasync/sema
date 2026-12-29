<p align="center">
  <img src="docs/assets/sema.svg" width="128" height="128" alt="Sema logo: a green tile with a rising trend line and an orange dot">
</p>

<h1 align="center">Sema</h1>

<p align="center">
  <strong>Research software that builds a monthly trend-following book over 17 US ETFs and prints it.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
</p>

**Research software, not investment advice. It makes no performance claim.**

Sema takes daily prices for 17 exchange-traded funds that cover stocks, bonds, commodities and
real estate. Each month it looks at every fund's trend over the past year, decides LONG or SHORT,
sizes the position by how much the fund moves, and prints the result as a *trend book*. It keeps a
forward record of that book, month by month, that is only ever appended to. It can also run as a
private Telegram bot that answers the same commands.

It is for people who study trend following and want readable code they can run and change: one
command prints a book with no account and no key, and every step from prices to weights is plain
Python with tests.

- **What the command prints:** the date and price source, one LONG or SHORT line per fund with its
  weight, the exposure by asset class, and a closing line saying the output is research and not
  advice.
- **Prices** come from Yahoo Finance through the `yfinance` library. They are fetched by you, for
  your own use, under Yahoo's terms. This repository contains no price data.
  `yfinance` is an unofficial client, and Yahoo's terms restrict automated collection and reuse
  of its data: check those terms before you use it, or bring your own data key.
- **No performance figure is published here**, for this book or any other output, and
  **there is no free backtest yet**. The backtest command needs your own paid data key.
- Nothing is traded for you. Decisions and losses are your own.

<p align="center">
  <a href="#see-it-work">See it work</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#how-it-works">How it works</a> |
  <a href="#set-it-up-with-your-ai-coding-agent">Agent setup</a> |
  <a href="#results-and-what-they-do-not-show">Results</a> |
  <a href="#known-limits">Known limits</a> |
  <a href="#research-not-investment-advice">Not advice</a>
</p>

## See it work

This is the program's real output on made-up prices; your book will differ.

The prices are a seeded random walk for the 17 funds, the same synthetic panel the backtest tests
use. `uv run python scripts/sample_book.py` builds the book from them with the same steps as
`trend-book` and prints it with the same printer, fetching nothing. Seven of the 17 fund lines are
cut here:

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
...
LONG GLD [cmdty]  +4.63%
LONG DBC [cmdty]  +4.28%

Diversifier sleeve — size to your own risk; not a stock picker.
This is research output, not investment advice, and nothing is traded for you.
```

A weight is the share of the book in that fund: positive for LONG, negative for SHORT. When you run
`trend-book`, the top line names the price source it used.

## Quick start

You need git, [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. In a clone of this
repository:

Not on PyPI. The package named sema there is a different project. Install from this repository.

```bash
uv sync --locked
uv run python -m ai_sema trend-book
uv run python -m ai_sema trend-record
```

`trend-book` prints today's book in the format shown above. It stores the book under `state/` (ignored by git) and
builds it at most once a day, so a second run that day prints the stored book. `trend-record`
prints the forward record of the stored books, month by month and beside DBMF, a listed managed
futures ETF. A month is counted once it has closed, so on the day you start it shows the start date
and zero months priced. It reads the local record and, once a month has closed, fetches the closes it needs from the same price source.

When no book can be built and none is stored, `trend-book` prints the reason and exits non-zero.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.svg">
    <img src="docs/assets/how-it-works-light.svg" width="940" alt="Three boxes in a row. Prices: daily closes for 17 ETFs from Yahoo Finance via yfinance, or your own data key. Trend book: month-end closes, a 12-month trend that gives LONG or SHORT, sized by risk and capped per fund. Printed result: date and price source, one line per fund with its weight, exposure by asset class.">
  </picture>
</p>

1. **Prices.** With no data key, Sema fetches daily closes for the 17 funds from Yahoo Finance
   through `yfinance`. With your own data key it reads the same funds from that source instead, and
   the printed book names the source it used.
2. **Trend book.** The daily closes become month-end closes. A fund whose price is above where it
   was 12 months ago goes LONG, one below goes SHORT. Each position is sized by the inverse of the
   fund's volatility over the past 12 months and capped at 20% of the book, and the whole book is
   scaled toward a 10% yearly volatility, with leverage capped at 2. The 20% cap applies before that scaling, so a printed weight can be above 20%. The code is in
   `ai_sema/tsmom.py`.
3. **Printed result.** The book is printed as text, and stored with its date so the bot, the
   `basket` command and the forward record all read the same book.

## Set it up with your AI coding agent

**Copy this prompt into your coding agent, inside a clone of this repository.** It installs from
the lock file, prints one book and stops.

```text
Set up Sema in this folder and print one trend book.

1. Check that git, uv and Python 3.11 or later are available. If one is missing, say so and stop.
2. Read README.md and show me the commands you will run. Run nothing before my yes.
3. Install exactly as the README says: uv sync --locked. Sema is not on PyPI; never run pip install sema, which is a different project.
4. Run: uv run python -m ai_sema trend-book
5. Show me the output as printed, and tell me which price source it names.

Rules: never create, read or edit a .env file, and never enter a key or token. Do not run the
Telegram bot, trend-send, or any command that needs a key. Make no network call other than the
package install in step 3 and the price fetch that trend-book makes. Do not trade, and do not give investment advice from the output.
If a step fails, show the error and stop.
```

Works with Claude Code, GitHub Copilot, Cursor, or any agent that can run commands. A plain chat
window can give the instructions but cannot run them.

There is no skill file for agents in this repository. Setup is two commands, and Sema is a program
you run, not a library you wire into your own project, so the prompt above covers it.

## What is in it

- A cross-asset **trend book** (time-series momentum, TSMOM) over 17 ETFs, rebuilt at most once a day (`trend`, `basket`, `sell`).
- A **forward record** of that book, month by month, that is only ever appended to (`trend-record`).
- Experimental and unvalidated extras: a faster 40-day tilt (`basket-fast`), Canada baskets
  (`basket-canada`, `basket-fast-canada`), a stock momentum basket with no published result
  (`stock-basket`), and a per-stock probability (`predict`) that says **measured edge** when the
  model's past out-of-sample forecasts were right more often than the up-rate known at the time, by
  more than chance would explain, and not otherwise.

The status labels (VALIDATED, EXPERIMENTAL, UNVALIDATED) are the author's research status. With no
figure published, treat every output as unverified.

## Telegram commands

| Command | What it returns |
|---|---|
| `trend` | The cross-asset trend book (positions, regime, exposure, price source), built at most once per day, stored with its date and shared with `basket` |
| `trend-record` | The recorded trend book's live forward record, month by month and in total beside DBMF; the same lines as `python -m ai_sema trend-record` |
| `basket <budget> [n]` | Split a budget across the trend book's long legs (the funds it holds LONG) |
| `basket-fast <budget> [n]` | EXPERIMENTAL 40‑day trend tilt |
| `basket-canada <budget> [n]` | UNVALIDATED monthly trend basket over `canada.json` (EODHD data) |
| `basket-fast-canada <budget> [n]` | UNVALIDATED 40‑day Canada tilt |
| `stock-basket` | EXPERIMENTAL daily US stock momentum basket, read from the stored file and shown while fresh; no result is published |
| `predict <ticker>` | Calibrated P(win) over 15‑30d & 30‑60d for a US (`AAPL`) or Canada (`XIU.TO`) name, labelled a measured edge when past out-of-sample forecasts beat the up-rate known at the time by more than chance |
| `sell <shares> <ticker> …` | Graded sell % per holding from the 12‑month trend rule |
| `track` | Live P&L of every basket the bot has handed out |
| `untrack <id>` | Removes one tracked basket, by the id `track` shows |
| `status` / `help` | Research state and command menu |

Messages are case-insensitive and may start with a slash (`/trend` is the same as `trend`);
unrecognized input, including `/start`, returns the menu. The bot answers one chat, set by
`ALLOWED_CHAT_ID`, and ignores all others.

## Configuration

None of this is needed for the quick start. Settings are read from `.env` through python-dotenv;
none live in code. [docs/SETUP.md](docs/SETUP.md) has the full table and the steps from a fresh
clone to a running bot.

- `BOT_TOKEN` — Telegram bot token.
- `ALLOWED_CHAT_ID` — integer chat or channel id allowed to use the bot (others ignored).
- `PUBLIC_TREND_CHAT_ID` — optional, one chat id or `@channel` that also receives the public monthly trend message; unset sends nothing extra.
- `PUBLIC_TREND_DISCLOSURE` — disclosure text for that message; the public send is refused while it is empty.
- `PUBLIC_TREND_DATA_CREDIT` — optional data vendor credit line for that message; unset names no vendor.
- `SHARADAR_API_KEY` (or `NASDAQ_DATA_LINK_API_KEY`) — optional paid key for Sharadar US prices and fundamentals. Without it, `trend` and `basket` use Yahoo Finance prices and the reply names the source.
- `EODHD_API_KEY` — EODHD end-of-day data (Canada / TSX names, e.g. `XIU.TO`).
- `AI_SEMA_INDEX_TICKERS` — optional comma-separated universe override.
- `NEWS_FEEDS`, `SEMA_LLM_BACKEND` (`off`/`cli`/`bedrock`) — news and sentiment, off by default.

## Run the bot and the scheduled jobs

```bash
uv sync --locked
uv run python -m telegram_bot                   # the bot (long-polling)
```

The running bot writes `state/bot-commands.log` (git-ignored), with one dated line per handled
message giving the command name and its outcome: `answered`, `cooldown`, `degraded` with a cause,
or `failed` with the exception class and its root cause. It also holds one `build=stock-basket`
line per daily basket build: `written`, `refused` with the reason, or `failed` with the exception
class and its root cause. The log never holds the message text, amounts, tickers or the token. It
rotates at 1 MB and keeps two older files, 3 MB in total. The bot's error output shows time,
level, logger and exception class, and nothing more.

After an update, restart the bot's launch agent and check its health by hand. The script runs
`launchctl kickstart -k` on the agent (default label `com.pyultrasema.bot`, override with
`--label`), then lists each `python -m telegram_bot` process with its state and established
connections. It exits non-zero when the agent is not loaded, when no bot process is running, or
when more than one is (a second poller breaks the bot). It never contacts Telegram:

```bash
uv run python scripts/bot_restart_health.py
```

On a Mac, `scripts/mac_jobs.py` lists the four scheduled jobs (bot, `trend-send`, `stock-basket`,
`snapshot-refresh`) with each one's schedule, command and folder. `--dry-run` prints the rendered
definitions and changes nothing. `--install`, run by hand from the checkout that holds `.venv` and
`.env`, replaces and loads them: it stops a loaded bot before starting the new one and keeps a
changed earlier file as `<label>.plist.bak-N`. Times are the Mac's local time. The daily
`trend-send` job sends at most once a month. The `stock-basket` job repeats the bot's own daily
build at 07:00, which is safe because it fetches nothing.

```bash
uv run python scripts/mac_jobs.py
uv run python scripts/mac_jobs.py --dry-run
uv run python scripts/mac_jobs.py --install
```

Refresh the month-end universe and return-panel snapshots by hand. The refresh adds the complete
months after the newest month stored, and nothing else. It needs a Sharadar key and calls Sharadar
when you run it and at no other time. Both snapshots must already exist: run `universe-snapshot`,
then `return-panel`. A second run on the same day adds nothing and exits 0, so it is safe to call
from a daily job:

```bash
uv run python -m ai_sema snapshot-refresh
```

Write the daily stock-basket file that the bot's `stock-basket` reply reads. It reads held
month-end snapshots, fetches nothing, writes no experiment record and needs no setting. It writes
the current or the previous month and no older one. When the month-end data is absent or older, it
prints one line, exits 1 and leaves the stored file as it was. The reply shows a file for at most
one day after it was prepared, so the running bot builds it at start and once on each later local
day, and logs a refusal or failure and tries again the next day. To build it by hand:

```bash
uv run python -m ai_sema.basket_artifact
```

Record this month's trend book and send it to the configured chat, once per calendar month. The
message holds the book, the ETFs that changed side since the previous recorded book, the forward
record and the fixed research-not-advice line. Call it every day: the earliest run that completes
in a month sends, later runs that month send nothing, and a failed run exits non-zero and is
retried by the next one. It needs `BOT_TOKEN` and `ALLOWED_CHAT_ID`. When `PUBLIC_TREND_CHAT_ID` is
set, a separate impersonal message then goes to that destination, at most once a month. It is
refused, with the reason printed, when the disclosure text is empty or any recorded book used the
free keyless or an unrecognised price source. A public refusal or failure does not change the
private send or the exit code. After an unconfirmed public send, delete
`state/trend-book-public-sent/<YYYY-MM>.json` by hand to allow another attempt:

```bash
uv run python -m ai_sema trend-send
```

## Research commands

These need your own paid data key (`SHARADAR_API_KEY`); there is no free-source backtest yet.

```bash
# Backtest the trend book
uv run python -m ai_sema.tsmom_backtest --live --start 2006-01-01 --end 2026-06-30
# Cross-sectional rank walk-forward (each step tested on later, unseen data)
# survivorship-free with --pit (keeps stocks that were later delisted)
uv run python -m ai_sema.rank --live --lookback-days 2000 --top-n 3,5,10 --pit
```

## Work on the project

```bash
uv sync --locked
uv run pytest -q                 # default suite; uses no key and no network
uv run pytest -m acceptance      # the labels battery (tests that check the research labels), deselected from the default run
```

`tests/test_tsmom_backtest.py` pins the backtest's calculation on seeded synthetic prices, not on
real ones. The acceptance battery in `tests/test_acceptance_owner_value.py` checks three rules for
the labels: one entry is labelled VALIDATED, every other signal or model is labelled EXPERIMENTAL
or UNVALIDATED, and each model reports its own out-of-sample skill rather than an in-sample number.
It runs in continuous integration as its own blocking job, `owner-value-battery`.

## Results and what they do not show

**No result is published.** The research experiments in this repository have no published result:
no backtest figure, no forward-record figure and no figure for any experiment. The table below
lists each entry, its research label and the commands that show it; the result column is empty
because there is nothing to report.

## Owner-value contract

| entry name | status | Telegram commands | result |
|---|---|---|---|
| cross-asset-trend-book | VALIDATED | `trend`, `trend-record`, `basket`, `sell` | — |
| fast-trend-tilt | EXPERIMENTAL | `basket-fast` | — |
| win-probability | UNVALIDATED | `predict` | — |
| stock-momentum-basket | EXPERIMENTAL | `stock-basket` | experiment: no result is published |
| basket-canada | UNVALIDATED | `basket-canada` | — |
| basket-fast-canada | UNVALIDATED | `basket-fast-canada` | — |

Bookkeeping commands, which carry no validation label: `track`, `untrack`, `status`, `help`.

What this does not show:

- A VALIDATED label is the author's research status for the entry. It is not a measured result
  you can check here, because no figure is published.
- The forward record is real but young: it starts on the day you run `trend-book` and counts
  closed months, so a new clone shows zero months priced.
- The backtest needs licensed data that is not in this repository. Its test checks the arithmetic
  on synthetic prices, not any outcome.

## Known limits

- With no key, prices come from Yahoo Finance through `yfinance`, which is an unofficial client.
  A fetch can fail, be slow or return gaps. When no book can be built and none is stored,
  `trend-book` prints the reason and exits non-zero.
- The book is rebuilt at most once a day and changes side at month ends, so it does not follow
  moves within a month.
- The universe is fixed: 17 US-listed ETFs, named in `ai_sema/tsmom.py`.
- There is no free-source backtest. You cannot check the book's history here without a paid key.
- The scheduling helper `scripts/mac_jobs.py` and the restart check are for macOS launch agents.
- The Telegram bot answers a single chat. It is a private tool, not a service for many users.

## Security

- Keys and tokens go in `.env`, which git ignores; `.env.example` lists the names with no values.
  Never commit `.env`.
- The bot ignores every chat except `ALLOWED_CHAT_ID`.
- The command log holds command names and outcomes, never message text, amounts, tickers or the
  token.
- Apart from installing packages, the quick start needs no key and makes no network calls except the Yahoo Finance price fetches.

To report a vulnerability, use GitHub's private vulnerability reporting on this repository rather
than a public issue.

## Licence

Apache-2.0, see [LICENSE](LICENSE).

## Research, not investment advice

Sema is research software. Its output is not investment advice, not a recommendation to buy or sell
any security, and not a statement about how any strategy will perform. No performance figure is
published, and the labels in this README are research status, not evidence. Nothing is traded for
you, and any decision you make with the output, and any loss, is your own.
