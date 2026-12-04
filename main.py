"""Entry point del progetto: ``python main.py train --profile {full,reduced}``."""

import argparse
from collections.abc import Sequence

from src import config
from src.trainer import run_profile


def build_parser() -> argparse.ArgumentParser:
    """Costruisce il parser degli argomenti."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fine-tuning con encoder congelato")
    train.add_argument("--profile", choices=tuple(config.TRAIN_PROFILES), required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Esegue il sottocomando richiesto."""
    args = build_parser().parse_args(argv)
    if args.command == "train":
        run_profile(args.profile)


if __name__ == "__main__":
    main()
