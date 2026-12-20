"""Command-line entry point: `python -m bank_mlops <command>` (the Makefile wraps each one)."""

import argparse
import logging
from collections.abc import Callable

from bank_mlops import data
from bank_mlops.config import Settings, get_settings
from bank_mlops.download import download_dataset
from bank_mlops.reporting import markdown_table, write_markdown

Command = Callable[[Settings, argparse.Namespace], int]
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def cmd_info(settings: Settings, _args: argparse.Namespace) -> int:
    """Print the effective configuration, hiding anything that looks like a credential."""
    for name, value in settings.model_dump().items():
        shown = "***" if "@" in str(value) else value
        print(f"{name:32} {shown}")
    return 0


def cmd_download(settings: Settings, args: argparse.Namespace) -> int:
    download_dataset(settings.raw_dir, force=args.force)
    return 0


def cmd_prepare(settings: Settings, _args: argparse.Namespace) -> int:
    csv_path = settings.raw_dir / "bank-additional-full.csv"
    reference_path, production_path = data.prepare(
        csv_path, settings.processed_dir, settings.reference_end_period
    )
    print(f"Wrote {reference_path} and {production_path}")
    return 0


def cmd_profile(settings: Settings, _args: argparse.Namespace) -> int:
    """Write rows, subscription rate and macro indicators per month to reports/data_profile.md."""
    reference, production = data.load_processed(settings.processed_dir)
    path = write_markdown(
        settings.reports_dir / "data_profile.md",
        [
            "# Data profile by month",
            f"Reference (training) rows: {len(reference):,}. "
            f"Production (replayed) rows: {len(production):,}. "
            f"Reference ends at {settings.reference_end_period}.",
            markdown_table(data.summarise_by_period(reference)),
            markdown_table(data.summarise_by_period(production)),
        ],
    )
    print(f"Wrote {path}")
    return 0


COMMANDS: dict[str, tuple[str, Command]] = {
    "info": ("Show the effective configuration", cmd_info),
    "download": ("Download the UCI Bank Marketing dataset", cmd_download),
    "prepare": ("Clean the data and split it into reference and production", cmd_prepare),
    "profile": ("Write a per-month data profile to reports/", cmd_profile),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bank-mlops", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    parsers = {name: sub.add_parser(name, help=text) for name, (text, _) in COMMANDS.items()}
    parsers["download"].add_argument("--force", action="store_true", help="Download again")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    args = build_parser().parse_args(argv)
    _, command = COMMANDS[args.command]
    return command(get_settings(), args)
