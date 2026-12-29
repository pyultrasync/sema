import os

from dotenv import load_dotenv


def load_config() -> tuple[str, int]:
    load_dotenv()
    token = os.environ["BOT_TOKEN"]
    allowed_chat_id = int(os.environ["ALLOWED_CHAT_ID"])
    return token, allowed_chat_id


def load_public_config() -> tuple[str, str, str]:
    """The optional public destination, its holdings-disclosure text and its data credit; blank means unset."""
    load_dotenv()
    return (
        os.environ.get("PUBLIC_TREND_CHAT_ID", "").strip(),
        os.environ.get("PUBLIC_TREND_DISCLOSURE", "").strip(),
        os.environ.get("PUBLIC_TREND_DATA_CREDIT", "").strip(),
    )
