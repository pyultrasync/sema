"""Print a trend book built on made-up prices, for the README sample.

Uses the seeded synthetic month-end panel from tests/test_tsmom_backtest.py and the same three
steps as ai_sema.tsmom.todays_book, then the bot's own printer. Fetches nothing.

    uv run python scripts/sample_book.py
"""

import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_sema import tsmom
from ai_sema.trend_book_store import TrendBook
from telegram_bot.formatting import format_trend_reply
from tests.test_tsmom_backtest import _synthetic_panel

prices = _synthetic_panel()
weights = tsmom.target_weights(prices)
scale = tsmom.realized_vol_scale(tsmom.backtest(prices))
book = {etf: scale * w for etf, w in weights.items()}
print(format_trend_reply(TrendBook(datetime.date(2026, 12, 1), "made-up prices, fixed seed", book)))
