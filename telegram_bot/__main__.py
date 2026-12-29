from .bot import build_application, start_logging
from .config import load_config


def main() -> None:
    try:
        token, allowed_chat_id = load_config()
    except KeyError as exc:
        raise SystemExit(
            f"telegram_bot: missing environment variable {exc.args[0]}; "
            "set BOT_TOKEN and ALLOWED_CHAT_ID (env or .env) to start the live bot"
        ) from None
    start_logging()
    application = build_application(token, allowed_chat_id)
    try:
        application.run_polling()
    except Exception as exc:
        # The library's invalid-token error repeats the token, so only the class is printed.
        raise SystemExit(f"telegram_bot: stopped by {type(exc).__name__}") from None


if __name__ == "__main__":
    main()
