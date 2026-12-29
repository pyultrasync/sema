import sys

from ai_sema.cli import cli

NO_COMMAND_MESSAGE = "ai_sema: no command given; run `python -m ai_sema --help` to list commands"


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        raise SystemExit(NO_COMMAND_MESSAGE)
    cli.main(args=args, prog_name="ai_sema")


if __name__ == "__main__":
    main()
