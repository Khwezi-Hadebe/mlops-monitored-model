"""Command-line entry point: `python -m bank_mlops <command>` (the Makefile wraps each one)."""

import argparse
import logging
from collections.abc import Callable

from bank_mlops.config import Settings, get_settings

Command = Callable[[Settings, argparse.Namespace], int]
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def cmd_info(settings: Settings, _args: argparse.Namespace) -> int:
    """Print the effective configuration, hiding anything that looks like a credential."""
    for name, value in settings.model_dump().items():
        shown = "***" if "@" in str(value) else value
        print(f"{name:32} {shown}")
    return 0


COMMANDS: dict[str, tuple[str, Command]] = {
    "info": ("Show the effective configuration", cmd_info),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bank-mlops", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, _) in COMMANDS.items():
        sub.add_parser(name, help=help_text)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    args = build_parser().parse_args(argv)
    _, command = COMMANDS[args.command]
    return command(get_settings(), args)
