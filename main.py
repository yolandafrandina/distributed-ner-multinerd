"""Entry point del progetto.

``python main.py train --profile {full,reduced}``: fine-tuning con encoder congelato.
``python main.py evaluate [--workers N] [--no-cache]``: valutazione finale sul test.
``python main.py measure [--only {cache,speedup,batch}]``: misure sul validation.

Soglie, stile, lingua e split non sono opzioni: vengono solo da ``src/config.py``.
"""

import argparse
import logging
import sys
from collections.abc import Sequence

from src import config
from src.benchmark import run_benchmarks
from src.pipeline import run_evaluation
from src.trainer import run_profile


def build_parser() -> argparse.ArgumentParser:
    """Costruisce il parser degli argomenti."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fine-tuning con encoder congelato")
    train.add_argument("--profile", choices=tuple(config.TRAIN_PROFILES), required=True)
    evaluate = commands.add_parser(
        "evaluate", help="baseline e fine-tuned sul test (1.000 frasi)"
    )
    evaluate.add_argument(
        "--workers",
        type=int,
        choices=range(1, config.MAX_WORKERS + 1),
        default=config.NUM_WORKERS,
        help="worker del motore (default: %(default)s)",
    )
    evaluate.add_argument(
        "--no-cache", action="store_true", help="non usa la cache delle predizioni"
    )
    measure = commands.add_parser(
        "measure", help="misure di cache, speedup e batch sul validation"
    )
    measure.add_argument(
        "--only",
        choices=config.BENCHMARK_NAMES,
        default=None,
        help="una sola misura (default: tutte)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Esegue il sottocomando richiesto."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "train":
        run_profile(args.profile)
    elif args.command == "evaluate":
        paths = run_evaluation(args.workers, config.USE_CACHE and not args.no_cache)
        print("scritti:\n  " + "\n  ".join(str(p) for p in paths))
    elif args.command == "measure":
        paths = run_benchmarks(args.only)
        print("scritti:\n  " + "\n  ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
