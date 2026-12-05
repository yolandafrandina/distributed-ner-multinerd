"""Test del CLI (main.py): parsing e smistamento, senza caricare modelli."""

from pathlib import Path

import pytest

import main
from main import build_parser
from src import config


@pytest.mark.parametrize("profile", ["full", "reduced"])
def test_train_profile_is_parsed(profile: str) -> None:
    args = build_parser().parse_args(["train", "--profile", profile])
    assert (args.command, args.profile) == ("train", profile)


@pytest.mark.parametrize(
    "argv", [[], ["train"], ["train", "--profile", "huge"], ["predict"]]
)
def test_invalid_arguments_exit(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_evaluate_defaults() -> None:
    args = build_parser().parse_args(["evaluate"])
    assert (args.command, args.workers, args.no_cache) == (
        "evaluate",
        config.NUM_WORKERS,
        False,
    )


@pytest.mark.parametrize("workers", range(1, config.MAX_WORKERS + 1))
def test_evaluate_accepts_workers_up_to_the_maximum(workers: int) -> None:
    args = build_parser().parse_args(["evaluate", "--workers", str(workers)])
    assert args.workers == workers


def test_evaluate_no_cache_flag() -> None:
    assert build_parser().parse_args(["evaluate", "--no-cache"]).no_cache is True


@pytest.mark.parametrize("workers", ["0", str(config.MAX_WORKERS + 1), "-1", "x"])
def test_evaluate_rejects_invalid_workers(workers: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["evaluate", "--workers", workers])


def test_measure_defaults_and_choices() -> None:
    assert build_parser().parse_args(["measure"]).only is None
    for name in config.BENCHMARK_NAMES:
        assert build_parser().parse_args(["measure", "--only", name]).only == name
    with pytest.raises(SystemExit):
        build_parser().parse_args(["measure", "--only", "tutto"])


@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate", "--threshold", "0.5"],
        ["evaluate", "--split", "validation"],
        ["evaluate", "--style", "simple"],
        ["measure", "--threshold", "0.5"],
        ["measure", "--split", "test"],
        ["train", "--profile", "full", "--split", "test"],
    ],
)
def test_no_option_can_change_thresholds_or_split(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["evaluate"], (config.NUM_WORKERS, config.USE_CACHE)),
        (["evaluate", "--workers", "2", "--no-cache"], (2, False)),
        (["evaluate", "--workers", "1"], (1, config.USE_CACHE)),
    ],
)
def test_main_passes_evaluate_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected: tuple[int, bool],
) -> None:
    calls: list[tuple[object, ...]] = []

    def fake(*args: object) -> tuple[Path, Path, Path]:
        calls.append(args)
        return Path("a.json"), Path("b.json"), Path("c.csv")

    monkeypatch.setattr(main, "run_evaluation", fake)
    main.main(argv)
    assert calls == [expected]
    assert "c.csv" in capsys.readouterr().out


@pytest.mark.parametrize("only", [None, "cache"])
def test_main_passes_measure_option(
    monkeypatch: pytest.MonkeyPatch, only: str | None
) -> None:
    calls: list[str | None] = []
    monkeypatch.setattr(
        main, "run_benchmarks", lambda name: calls.append(name) or [Path("x")]
    )
    main.main(["measure"] if only is None else ["measure", "--only", only])
    assert calls == [only]
