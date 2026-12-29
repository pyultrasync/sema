"""The one fixed not-advice line that ends every advice-shaped bot reply."""

NOT_ADVICE_LINE = ("This is research output, not investment advice, and nothing is traded for you.")


def end_with_not_advice(text: str) -> str:
    """Return text with the fixed line as its last line; call it once, on the finished reply text."""
    return f"{text}\n{NOT_ADVICE_LINE}"
