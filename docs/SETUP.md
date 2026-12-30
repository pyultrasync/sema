# Setup: from a fresh clone to a running bot

## 1. Install

You need git and [uv](https://docs.astral.sh/uv/), with Python 3.11 or newer.

```bash
git clone https://github.com/pyultrasync/sema.git
cd sema
uv sync --locked
cp .env.example .env
```

`uv sync --locked` is the command CI uses. Your settings go in `.env`. Git ignores that file; never commit it.

## 2. Settings

The bot, `trend-send` and `trend-book` read `.env`. A variable already set in the shell wins over the file.

Other commands do not read `.env`. Run them like this when they need a key (section 9 says which do):

```bash
uv run python -m dotenv -f .env run --no-override python -m ai_sema <command>
```

| Setting | Required | What it is for |
|---|---|---|
| `BOT_TOKEN` | Yes | Telegram bot token from @BotFather. |
| `ALLOWED_CHAT_ID` | Yes | One integer chat id. Other chats are ignored, and the monthly trend book goes here. |
| `PUBLIC_TREND_CHAT_ID` | No | One chat id or @channel for a separate public monthly message. Empty sends nothing extra. |
| `PUBLIC_TREND_DISCLOSURE` | Only with `PUBLIC_TREND_CHAT_ID` | Holdings-disclosure text. The public send is refused while it is empty. |
| `PUBLIC_TREND_DATA_CREDIT` | No | Vendor credit line in the public message. |
| `SHARADAR_API_KEY` | No (paid) | US prices and stock data. |
| `NASDAQ_DATA_LINK_API_KEY` | No | Used for the same key when `SHARADAR_API_KEY` is empty. |
| `EODHD_API_KEY` | No | Prices for the Canada baskets and exchange-suffixed tickers such as XIU.TO. |
| `AI_SEMA_INDEX_TICKERS` | No | Comma-separated override of the built-in ticker list used by rank research. |
| `AI_SEMA_LEDGER_PATH` | No | Paper ledger file. Default `~/.ai_sema/paper_ledger.jsonl`. |
| `SEMA_TRACK_LEDGER` | No | File of baskets shown by `track`. Default `state/baskets.jsonl`. |
| `NEWS_FEEDS` | No | Comma-separated feed URLs replacing the defaults. Research only. |
| `NEWS_ARCHIVE_PATH` | No | News archive file. Default `state/news_archive.jsonl`. |
| `SEMA_LLM_BACKEND` | No | News sentiment backend: `off`, `cli` or `bedrock`. Empty is off. No bot command uses it. |
| `SEMA_LLM_CLI_BIN` | No | Program for the `cli` backend. Default `claude`. |
| `SEMA_LLM_CLI_TIMEOUT` | No | Whole seconds allowed for the `cli` backend. Default 60. |
| `SEMA_BEDROCK_REGION` | No | AWS region for the `bedrock` backend. |
| `SEMA_BEDROCK_MODEL_ID` | Only for `bedrock` | Model id for the `bedrock` backend. |
| `AWS_REGION` | No | Region used when `SEMA_BEDROCK_REGION` is empty. |
| `AI_SEMA_SNAPSHOT_PIN` | No | Replays one stored price snapshot in research. Leave it empty for the bot, because it also changes the prices bot replies use. |
| `AI_SEMA_SHARADAR_EXPORT` | No (off) | Month-end builds and the refresh download SEP (US stock) prices in bulk. |
| `AI_SEMA_DAILY_PANEL` | No (off) | Allows the daily price panel builder. |
| `AI_SEMA_SEARCH_LOOP` | No (off) | Allows the walk-forward search loop. |
| `AI_SEMA_LEARNING_BASKET_ELIGIBILITY` | No (off) | The learning track uses the basket's thirteen-month eligibility rule. |
| `AI_SEMA_LEARNED_RANKER_SECOND_BLOCK` | No (off) | Opens the second search block, 2018-01 to 2026-10, for the learned ranker. |
| `AI_SEMA_SCORE_COSTED_BENCHMARK` | No (ON when empty) | Charges the equal-weight benchmark its own turnover cost. `0`, `false`, `no` or `off` turns it off. |

For the on/off settings, the on-values are `1`, `true`, `yes` and `on`.

To find your chat id, do this before starting the bot:

1. Send your bot a message in Telegram.
2. Open `https://api.telegram.org/bot<token>/getUpdates`, with your token in place of `<token>`.
3. Read `message.chat.id` and put that number in `ALLOWED_CHAT_ID`.

Keep that address private: it contains your token.

## 3. Without a paid key

Fill in only `BOT_TOKEN` and `ALLOWED_CHAT_ID`. Every other setting can stay empty.

These work:

- `trend`, `basket` and the private monthly trend book use free Yahoo Finance prices. The reply names the price source.
- `predict` works for US tickers. It always uses Yahoo Finance for them.
- `status`, `help` and `untrack` work as usual.

Without a Sharadar key:

- `basket-fast` replies that it could not be built.
- `sell` reports no usable price history.
- `track` carries US holdings at cost and flags the missing prices.
- Month-end snapshots cannot be built, so `stock-basket` says no current basket is available.
- The public monthly message is refused if any recorded book used Yahoo prices.

Without `EODHD_API_KEY`:

- `basket-canada` and `basket-fast-canada` reply that the key is missing.
- `predict` fails for tickers such as XIU.TO.

## 4. Start the bot

```bash
uv run python -m telegram_bot
```

Then send `help` from the allowed chat. Ctrl-C stops the bot.

Run only one bot at a time; a second one breaks it. Stop this one before installing the scheduled jobs.

The bot writes `state/bot-commands.log`, which git ignores:

- One dated line per handled message: the command name and the outcome. The outcome is `answered`, `cooldown`, `degraded` with a cause, or `failed` with the exception class and its root cause.
- One `build=stock-basket` line per daily basket build: `written`, `refused` with the reason, or `failed` with the exception class and its root cause.
- It never holds message text, amounts, tickers or the token.
- It rotates at 1 MB and keeps two older files, 3 MB in total.

The bot's error output shows the time, level, logger, line number and exception class, and nothing more.

## 5. Bot commands

Budgets are in USD. A leading slash and any letter case work: `/Trend` is the same as `trend`. Any other message, `/start` included, returns the menu.

| Command | What it does |
|---|---|
| `trend` | Today's cross-asset trend book. |
| `trend-record` | The recorded trend book's live forward record, month by month and in total beside DBMF. Not a backtest. |
| `basket <budget> [n]` | Splits a budget across the trend diversifier's long legs, for example `basket 10000 10`. |
| `basket-fast <budget> [n]` | EXPERIMENTAL faster (40-day) trend tilt; figures not reproduced. |
| `basket-canada <budget> [n]` | UNVALIDATED monthly trend basket over your `canada.json` list, using EODHD data. The list is loaded on each run. |
| `basket-fast-canada <budget> [n]` | UNVALIDATED 40-day Canada tilt; figures not reproduced. |
| `stock-basket` | EXPERIMENTAL daily US stock momentum basket, read from the stored file and shown only when fresh. It did not pass our own final evaluation. |
| `sell <shares> <ticker>` | Graded sell percentage per holding from the 12-month trend. Takes several holdings, for example `sell 100 SPY 50 TLT`. |
| `predict <ticker>` | Calibrated probability of a price rise, P(win), over 15-30 and 30-60 days for a US or Canada (such as XIU.TO) name, and whether the model has a measured edge on it. |
| `track` | Live profit and loss of every basket this bot has handed out. Baskets are recorded automatically. |
| `untrack <id>` | Removes one tracked basket, by the id `track` shows. |
| `status` | What is validated and what is not, and the research state. |
| `help` | The command menu. |

## 6. Scheduled jobs

These jobs are for a Mac only. All times are the Mac's local time.

```bash
uv run python scripts/mac_jobs.py            # list the jobs
uv run python scripts/mac_jobs.py --dry-run  # print the definitions, change nothing
uv run python scripts/mac_jobs.py --install  # write the definitions and load the jobs
```

The install needs `.venv` and `.env` in the checkout. It stops a loaded job before starting the new one, and keeps a changed earlier definition as `<label>.plist.bak-N`.

| Job | Schedule | What it does |
|---|---|---|
| `com.pyultrasema.bot` | Starts at login, kept alive | Runs the bot. |
| `com.pyultrasema.trend-send` | Daily at 08:00 | Produces the monthly trend book: records the month's book and sends it at most once per calendar month. A failed run is retried the next day. |
| `com.pyultrasema.stock-basket` | Daily at 07:00 | Builds the stock-basket file from held snapshots. Fetches nothing. |
| `com.pyultrasema.snapshot-refresh` | Day 2 of each month at 06:00 | Adds complete months to the month-end snapshots. Needs a Sharadar key. |

Logs are in `~/Library/Logs/pyultrasema-<job>.log`, for example `pyultrasema-bot.log`.

The refresh is refused until both first snapshots exist. Build them once, in this order:

```bash
uv run python -m dotenv -f .env run --no-override python -m ai_sema universe-snapshot
uv run python -m dotenv -f .env run --no-override python -m ai_sema return-panel
```

Without a Sharadar key the last two jobs in the table report a refusal. The first two still work.

The refresh adds only the complete months after the newest one stored. A second run on the same day adds nothing and exits 0. To run it by hand:

```bash
uv run python -m dotenv -f .env run --no-override python -m ai_sema snapshot-refresh
```

### The monthly send

To send this month's book now:

```bash
uv run python -m ai_sema trend-send
```

The message goes to `ALLOWED_CHAT_ID`. It holds the book, the ETFs that changed side since the previous recorded book, the forward record and the research-not-advice line.

The first run that completes in a month sends it, and later runs that month send nothing. A failed run exits 2 and the next run tries again. If Telegram took the message but the run could not record that, the next run sends it again.

### The public monthly message

When `PUBLIC_TREND_CHAT_ID` is set, a separate message goes there after the private one, at most once a month. It is refused, with the reason printed, when:

- `PUBLIC_TREND_DISCLOSURE` is empty.
- Any recorded book used Yahoo Finance or an unrecognised price source.
- Any recorded book holds a ticker outside the 17 US ETFs.

A public refusal or failure does not change the private send or the exit code. The next run tries again after a refusal.

When a public send is unconfirmed, it is not repeated. Check the channel first. To allow another attempt, delete `state/trend-book-public-sent/<YYYY-MM>.json` by hand.

### The stock-basket file

The running bot builds this file at start and once on each later day. The `stock-basket` job does the same build. To make it by hand:

```bash
uv run python -m ai_sema.basket_artifact
```

It writes `state/artifacts/stock-basket.json` from the held month-end snapshots. It fetches nothing and needs no setting.

It only writes a basket for the current or the previous month. When the month-end data is missing or older, it prints one line, exits 1 and leaves the stored file as it was. The bot shows a file for at most one day after the day it was prepared.

## 7. Restart after an update

```bash
git pull
uv sync --locked
uv run python scripts/bot_restart_health.py
```

The script restarts the bot job, lists each bot process with its connections, and must end with `OK: one bot process running`. It never contacts Telegram. For a job with another label, add `--label <label>`.

| Exit code | Meaning |
|---|---|
| 0 | One bot process is running. |
| 1 | No bot process is running, or more than one is. |
| 2 | The bot job is not installed or loaded. Nothing was restarted. |
| 3 | The restart itself failed. |

Also restart the bot after editing `.env`. The other jobs start fresh on each run, so they need no restart.

If `scripts/mac_jobs.plist` changed or the checkout moved, run `uv run python scripts/mac_jobs.py --install` again.

## 8. Owner-value contract: what the labels mean

Output is research, not advice; nothing is traded. No performance figure is published for any entry.

| Entry name | Status | Telegram commands | Result line in the bot |
|---|---|---|---|
| cross-asset-trend-book | VALIDATED | `trend`, `trend-record`, `basket`, `sell` | none |
| fast-trend-tilt | EXPERIMENTAL | `basket-fast` | none |
| win-probability | UNVALIDATED | `predict` | none |
| stock-momentum-basket | EXPERIMENTAL | `stock-basket` | experiment: no result is published |
| basket-canada | UNVALIDATED | `basket-canada` | none |
| basket-fast-canada | UNVALIDATED | `basket-fast-canada` | none |

Bookkeeping commands, which carry no validation label: `track`, `untrack`, `status`, `help`.

`uv run python -m ai_sema contract` prints the same labels from the code.

- **VALIDATED**: only the cross-asset trend book (`trend`, `trend-record`, `basket`, `sell`). This is the author's research status; no performance figure is published in this repository. `trend-record` shows the live record, and the `sell` reply says its rule is not validated per ticker.
- **EXPERIMENTAL**: shown for research, with no validated edge. The `basket-fast` figures are not reproduced in the repository, and `stock-basket` did not pass our own final evaluation, whose figures are not published.
- **UNVALIDATED**: no backtested edge is established. The Canada baskets have no backtested figures for that list, and `predict` has no committed out-of-sample record.

Other wording you will see in replies:

- `EXPERIMENTAL / UNVALIDATED: not a validated edge` is in the heading of the `stock-basket` reply.
- `basket-fast-canada` is headed EXPERIMENTAL, but its universe is UNVALIDATED.
- `experiment: no result is published` is the line the `stock-basket` reply and the status reply carry for the stock basket. It means that no figures are published. The basket did not pass our own final evaluation.
- `measured edge` or `no measured edge` in `predict` says whether past out-of-sample forecasts for that ticker and horizon were right more often than the up-rate known at the time, by more than chance. It does not change the UNVALIDATED label.

## 9. Commands run by hand

`uv run python -m ai_sema --help` lists every command. This table shows how the main ones get their data key:

| Command | What it does | Data key |
|---|---|---|
| `python -m ai_sema trend-book` | Prints today's trend book and stores it. | Optional Sharadar key, read from `.env`. Yahoo Finance without it. |
| `python -m ai_sema trend-record` | Prints the forward record. | None for books built on Yahoo prices. Sharadar for books built with that key; does not read `.env`. |
| `python -m ai_sema trend-send` | Sends the monthly book. | As `trend-book`. |
| `python -m ai_sema universe-snapshot`, `return-panel`, `snapshot-refresh` | Build and extend the month-end snapshots. | Sharadar; do not read `.env`. |
| `python -m ai_sema.basket_artifact` | Writes the stock-basket file. | None. |
| `python -m ai_sema.tsmom_backtest --live` | Backtests the trend book. | Sharadar; does not read `.env`. |
| `python -m ai_sema.rank --live` | Tests a ranking of stocks step by step, each time on later data. | None. Sharadar for `--pit`; does not read `.env`. |

For a command that does not read `.env`, use the `dotenv` line from section 2 or set the key in the shell.

Sema builds the trend book at most once a day. A second run that day prints the stored book, and the bot's `trend` and `basket` use the same one. When no book can be built and none is stored, `trend-book` prints the reason and exits 2.

The forward record is only ever added to. It counts a month once a book from a later month closes it, and its returns are after a 0.05% cost on turnover.

The two research commands:

```bash
# Backtest the trend book
uv run python -m dotenv -f .env run --no-override python -m ai_sema.tsmom_backtest --live --start 2006-01-01 --end 2026-06-30
# Test the stock ranking; --pit also keeps stocks that were later delisted
uv run python -m dotenv -f .env run --no-override python -m ai_sema.rank --live --lookback-days 2000 --top-n 3,5,10 --pit
```

## 10. Tests

```bash
uv run pytest -q             # the default suite
uv run pytest -m slow        # the slow tests
uv run pytest -m acceptance  # the checks on the research labels
```

No test needs a key. The default run leaves out the other two groups, and CI runs all three.

The acceptance tests check three rules: exactly one entry is VALIDATED, every other one is EXPERIMENTAL or UNVALIDATED, and each model reports its skill on data it was not trained on.

`tests/test_tsmom_backtest.py` checks the backtest's arithmetic on made-up prices. It says nothing about real results.
