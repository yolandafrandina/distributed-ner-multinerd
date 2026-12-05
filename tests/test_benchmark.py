"""Test di src.benchmark: nessun modello reale, nessun test split."""

import csv
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psutil
import pytest
import torch

from src import benchmark, config
from src.benchmark import Outcome, Row
from src.data_ingestion import Sentence
from src.multiprocess_engine import ShardStats

REF = "reference_4threads"


def _rows(name: str, **columns: Sequence[float]) -> list[Row]:
    n = len(next(iter(columns.values())))
    return [
        {"repetition": r + 1, "config": name, **{k: v[r] for k, v in columns.items()}}
        for r in range(n)
    ]


# --- rotazione dell'ordine ---


def test_orders_rotate_by_one_each_repetition() -> None:
    assert benchmark.rotated_orders(["a", "b", "c"], 3) == [
        ["a", "b", "c"],
        ["b", "c", "a"],
        ["c", "a", "b"],
    ]


def test_orders_wrap_around_after_a_full_cycle() -> None:
    orders = benchmark.rotated_orders(["a", "b"], 3)
    assert orders == [["a", "b"], ["b", "a"], ["a", "b"]]


def test_every_configuration_is_first_once_in_a_cycle() -> None:
    configs = ["a", "b", "c", "d"]
    orders = benchmark.rotated_orders(configs, 4)
    assert sorted(o[0] for o in orders) == configs
    assert all(sorted(o) == configs for o in orders)


# --- mediane e speedup (valori a mano; gli outlier distinguono mediana e media) ---


def _speedup_rows() -> list[Row]:
    return [
        *_rows(REF, total_seconds=[10, 12, 100], predict_seconds=[6, 7, 70]),
        *_rows("workers_1", total_seconds=[30, 20, 90], predict_seconds=[24, 18, 80]),
        *_rows("workers_2", total_seconds=[16, 15, 50], predict_seconds=[12, 10, 40]),
        *_rows("workers_4", total_seconds=[10, 9, 60], predict_seconds=[6, 5, 50]),
    ]


def test_median_by_config_uses_the_median_not_the_mean() -> None:
    medians = benchmark.median_by_config(_speedup_rows(), ("total_seconds",))
    assert medians[REF]["total_seconds"] == 12
    assert medians["workers_4"]["total_seconds"] == 10
    assert list(medians) == [REF, "workers_1", "workers_2", "workers_4"]


def test_speedup_summary_against_one_worker_and_the_reference() -> None:
    summary = {r["config"]: r for r in benchmark.summarize_speedup(_speedup_rows())}
    w2, w4, ref = summary["workers_2"], summary["workers_4"], summary[REF]
    assert (w2["median_total_seconds"], w2["median_predict_seconds"]) == (16, 12)
    assert w2["speedup_total_vs_1_worker"] == pytest.approx(30 / 16)
    assert w2["speedup_predict_vs_1_worker"] == pytest.approx(24 / 12)
    assert w2["speedup_total_vs_reference"] == pytest.approx(12 / 16)
    assert w2["speedup_predict_vs_reference"] == pytest.approx(7 / 12)
    assert w4["speedup_total_vs_1_worker"] == pytest.approx(3.0)
    assert w4["speedup_predict_vs_1_worker"] == pytest.approx(4.0)
    assert w4["speedup_total_vs_reference"] == pytest.approx(1.2)
    assert ref["speedup_total_vs_reference"] == 1.0
    assert ref["speedup_total_vs_1_worker"] == pytest.approx(30 / 12)
    assert summary["workers_1"]["speedup_predict_vs_1_worker"] == 1.0


def test_cache_summary() -> None:
    rows = [
        *_rows("cold", seconds=[10, 12, 50]),
        *_rows("warm", seconds=[1, 2, 30]),
    ]
    summary = benchmark.summarize_cache(rows)
    assert [r["config"] for r in summary] == ["cold", "warm"]
    assert summary[0]["median_seconds"] == 12
    assert summary[1]["median_seconds"] == 2
    assert summary[1]["speedup_vs_cold"] == pytest.approx(6.0)
    assert summary[0]["speedup_vs_cold"] == 1.0


def test_batch_summary() -> None:
    rows = [
        *_rows("batch_1", seconds=[4, 5, 40], sentences_per_second=[40, 32, 4]),
        *_rows("batch_8", seconds=[2, 2, 9], sentences_per_second=[80, 80, 17]),
    ]
    summary = benchmark.summarize_batch(rows)
    assert summary[0] == {
        "config": "batch_1",
        "median_seconds": 5,
        "median_sentences_per_second": 32,
    }
    assert summary[1]["median_seconds"] == 2
    assert summary[1]["median_sentences_per_second"] == 80


# --- carico e macchina ---


def test_sample_load_uses_the_configured_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "BENCHMARK_CPU_SAMPLE_SECONDS", 0.05)
    intervals: list[float | None] = []
    real = psutil.cpu_percent

    def spy(interval: float | None = None, percpu: bool = False) -> float:
        intervals.append(interval)
        return real(interval=interval)

    monkeypatch.setattr(benchmark.psutil, "cpu_percent", spy)
    start = time.perf_counter()
    load = benchmark.sample_load()
    assert time.perf_counter() - start < 0.9  # non campiona per 1 s intero
    assert intervals == [0.05]
    assert 0.0 <= load["cpu_percent"] <= 100.0
    assert load["available_mib"] > 0


def test_machine_info_keys() -> None:
    info = benchmark.machine_info()
    assert set(info) == {
        "platform",
        "cpu",
        "physical_cores",
        "logical_cores",
        "ram_total_mib",
        "python",
        "torch",
        "gliner",
        "psutil",
        "started_at",
    }
    assert info["psutil"] == psutil.__version__
    assert info["torch"] == str(torch.__version__)


# --- le misure, con collaboratori sostituiti ---


@pytest.fixture
def fake_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        benchmark, "sample_load", lambda: {"cpu_percent": 7.0, "available_mib": 99.0}
    )


SENTENCES = [Sentence("validation", i, ("a",), ()) for i in range(16)]


def test_speedup_order_rotates_and_the_state_is_restored(
    monkeypatch: pytest.MonkeyPatch, fake_load: None
) -> None:
    calls: list[tuple[str, int]] = []
    models: list[object] = []

    def load_model(**kwargs: Any) -> object:
        models.append(object())
        calls.append(("load", torch.get_num_threads()))
        return models[-1]

    def predict_scored(model: object, *args: Any, **kwargs: Any) -> dict:
        calls.append(("predict", torch.get_num_threads()))
        return {}

    def engine(
        sentences: Sequence[Sentence], *args: Any, num_workers: int, **kwargs: Any
    ) -> tuple[dict, list[ShardStats]]:
        calls.append(("engine", num_workers))
        shards = [
            ShardStats(k, k * 4, k * 4 + 4, 1000 + k, 0.5 + k)
            for k in range(num_workers)
        ]
        return {1: []}, shards

    monkeypatch.setattr(benchmark, "load_model", load_model)
    monkeypatch.setattr(benchmark, "predict_scored", predict_scored)
    monkeypatch.setattr(benchmark, "predict_parallel_with_stats", engine)
    before = torch.get_num_threads()
    outcome = benchmark.measure_speedup(SENTENCES, 3)
    assert torch.get_num_threads() == before
    order = [(r["repetition"], r["config"]) for r in outcome.runs]
    assert order == [
        (1, REF), (1, "workers_1"), (1, "workers_2"), (1, "workers_4"),
        (2, "workers_1"), (2, "workers_2"), (2, "workers_4"), (2, REF),
        (3, "workers_2"), (3, "workers_4"), (3, REF), (3, "workers_1"),
    ]  # fmt: skip
    # il riferimento carica e predice con i thread configurati
    thread_calls = [c for c in calls if c[0] in ("load", "predict")]
    assert {t for _, t in thread_calls} == {config.BENCHMARK_REFERENCE_THREADS}
    assert len(models) == 3  # un caricamento per esecuzione del riferimento
    assert all(
        r["identical_to_first_engine_run"] for r in outcome.runs if r["config"] != REF
    )
    ref_row = next(r for r in outcome.runs if r["config"] == REF)
    assert (
        ref_row["total_seconds"] == ref_row["load_seconds"] + ref_row["predict_seconds"]
    )
    # sola predizione del motore = massimo dei tempi di shard
    w4 = next(r for r in outcome.runs if r["config"] == "workers_4")
    assert w4["predict_seconds"] == 3.5
    assert w4["cpu_percent"] == 7.0 and w4["available_mib"] == 99.0
    assert len(outcome.shards) == 3 * (1 + 2 + 4)
    assert {s["pid"] for s in outcome.shards} == {1000, 1001, 1002, 1003}
    assert {r["config"] for r in outcome.summary} == {
        REF,
        "workers_1",
        "workers_2",
        "workers_4",
    }


def test_speedup_flags_different_engine_predictions(
    monkeypatch: pytest.MonkeyPatch, fake_load: None
) -> None:
    results = iter([{1: []}, {1: [1]}, {1: []}])

    def engine(*args: Any, num_workers: int, **kwargs: Any) -> tuple[dict, list]:
        return next(results), [ShardStats(0, 0, 1, 1, 0.1)]

    monkeypatch.setattr(benchmark, "load_model", lambda **k: object())
    monkeypatch.setattr(benchmark, "predict_scored", lambda *a, **k: {})
    monkeypatch.setattr(benchmark, "predict_parallel_with_stats", engine)
    monkeypatch.setattr(config, "BENCHMARK_WORKERS", (1, 2, 4))
    outcome = benchmark.measure_speedup(SENTENCES, 1)
    flags = [
        r["identical_to_first_engine_run"] for r in outcome.runs if r["config"] != REF
    ]
    assert flags == [True, False, True]


def test_cache_uses_a_new_directory_per_repetition_and_compares_outputs(
    monkeypatch: pytest.MonkeyPatch, fake_load: None
) -> None:
    store: dict[Path, dict[int, list]] = {}
    seen: list[tuple[Path, bool, int, float]] = []

    def predict_cached(
        sentences: Sequence[Sentence], prompts: Any, spec: Any, **kwargs: Any
    ) -> dict[int, list]:
        folder = kwargs["cache_dir"]
        seen.append(
            (folder, kwargs["use_cache"], kwargs["num_workers"], kwargs["threshold"])
        )
        if folder not in store:
            store[folder] = {1: []}
        return store[folder]

    monkeypatch.setattr(benchmark, "predict_cached", predict_cached)
    outcome = benchmark.measure_cache(SENTENCES, 3)
    assert [(r["repetition"], r["config"]) for r in outcome.runs] == [
        (r, c) for r in (1, 2, 3) for c in ("cold", "warm")
    ]
    folders = [f for f, *_ in seen]
    assert folders[0] == folders[1] and folders[2] == folders[3]
    assert len(set(folders)) == 3
    assert all(
        (u, w, t) == (True, config.NUM_WORKERS, config.BASE_THRESHOLD)
        for _, u, w, t in seen
    )
    warm = [r["identical_to_cold"] for r in outcome.runs if r["config"] == "warm"]
    assert warm == [True, True, True]
    assert [r["config"] for r in outcome.summary] == ["cold", "warm"]


def test_batch_loads_the_model_once_with_one_thread(
    monkeypatch: pytest.MonkeyPatch, fake_load: None
) -> None:
    loads: list[int] = []
    calls: list[tuple[int, int]] = []

    def load_model(**kwargs: Any) -> object:
        loads.append(torch.get_num_threads())
        return object()

    def predict_scored(
        model: object, sentences: Sequence[Sentence], *a: Any, batch_size: int, **k: Any
    ) -> dict:
        calls.append((batch_size, torch.get_num_threads()))
        return {}

    monkeypatch.setattr(benchmark, "load_model", load_model)
    monkeypatch.setattr(benchmark, "predict_scored", predict_scored)
    monkeypatch.setattr(config, "BENCHMARK_BATCH_SIZES", (1, 8, 16))
    before = torch.get_num_threads()
    outcome = benchmark.measure_batch(SENTENCES, 3)
    assert torch.get_num_threads() == before
    assert loads == [1]
    assert [b for b, _ in calls] == [1, 8, 16, 8, 16, 1, 16, 1, 8]
    assert {t for _, t in calls} == {1}
    for row in outcome.runs:
        assert row["sentences_per_second"] == pytest.approx(
            len(SENTENCES) / float(row["seconds"] or 0)
        )
    assert [r["config"] for r in outcome.summary] == ["batch_1", "batch_8", "batch_16"]


# --- orchestrazione e file ---


def _fake_outcome(name: str) -> Outcome:
    run: Row = {c: 1 for c in benchmark.RUN_COLUMNS[name]}
    run.update(config="x", identical_to_cold=True, seconds=1.5)
    summary: Row = {c: 2 for c in benchmark.SUMMARY_COLUMNS[name]}
    shard: Row = {c: 3 for c in benchmark.SHARD_COLUMNS}
    return Outcome([run], [summary], [shard] if name == "speedup" else [])


@pytest.fixture
def orchestration(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    log: dict[str, list[Any]] = {"splits": [], "subsets": [], "measures": []}
    validation = [Sentence("validation", i, ("a",), ()) for i in range(600)]
    monkeypatch.setattr(
        benchmark,
        "download_split_files",
        lambda: {"train": Path("a"), "validation": Path("v"), "test": Path("t")},
    )

    def load_splits(files: dict[str, Path]) -> str:
        log["splits"].append(dict(files))
        return "splits"

    def build_subsets(splits: str, **kwargs: Any) -> dict[str, list[Sentence]]:
        log["subsets"].append(kwargs)
        return {"validation": validation}

    def fake(name: str) -> Any:
        def measure(sentences: Sequence[Sentence], repetitions: int) -> Outcome:
            log["measures"].append((name, len(sentences), repetitions))
            return _fake_outcome(name)

        return measure

    monkeypatch.setattr(benchmark, "load_splits", load_splits)
    monkeypatch.setattr(benchmark, "build_subsets", build_subsets)
    monkeypatch.setattr(
        benchmark, "_MEASURES", {n: fake(n) for n in config.BENCHMARK_NAMES}
    )
    return log


def test_benchmarks_never_ask_for_the_test_split(
    orchestration: dict[str, list[Any]], tmp_path: Path
) -> None:
    benchmark.run_benchmarks(reports_dir=tmp_path)
    assert orchestration["splits"] == [{"validation": Path("v")}]
    assert orchestration["subsets"] == [{"names": ("validation",)}]


def test_benchmarks_sizes_and_repetitions(
    orchestration: dict[str, list[Any]], tmp_path: Path
) -> None:
    benchmark.run_benchmarks(reports_dir=tmp_path)
    assert orchestration["measures"] == [
        ("cache", config.BENCHMARK_SENTENCES, config.BENCHMARK_REPETITIONS),
        ("speedup", config.BENCHMARK_SENTENCES, config.BENCHMARK_REPETITIONS),
        ("batch", config.BENCHMARK_BATCH_SENTENCES, config.BENCHMARK_REPETITIONS),
    ]
    assert (config.BENCHMARK_REPETITIONS, config.BENCHMARK_WORKERS) == (3, (1, 2, 4))
    assert config.BENCHMARK_BATCH_SIZES == (1, 4, 8, 16, 32)
    assert config.BENCHMARK_REFERENCE_THREADS == 4
    assert (config.BENCHMARK_BATCH_SENTENCES, config.BENCHMARK_SENTENCES) == (160, 500)


def test_all_the_expected_files_are_written(
    orchestration: dict[str, list[Any]], tmp_path: Path
) -> None:
    written = benchmark.run_benchmarks(reports_dir=tmp_path / "r")
    expected = {
        "benchmark_machine.json",
        "benchmark_cache_runs.csv",
        "benchmark_cache_summary.csv",
        "benchmark_speedup_runs.csv",
        "benchmark_speedup_summary.csv",
        "benchmark_speedup_shards.csv",
        "benchmark_batch_runs.csv",
        "benchmark_batch_summary.csv",
    }
    assert {p.name for p in written} == expected
    assert {p.name for p in (tmp_path / "r").iterdir()} == expected


def test_a_single_measure_does_not_overwrite_the_others(
    orchestration: dict[str, list[Any]], tmp_path: Path
) -> None:
    benchmark.run_benchmarks("cache", reports_dir=tmp_path)
    cache_runs = (tmp_path / "benchmark_cache_runs.csv").read_bytes()
    written = benchmark.run_benchmarks("batch", reports_dir=tmp_path)
    assert {p.name for p in written} == {
        "benchmark_machine.json",
        "benchmark_batch_runs.csv",
        "benchmark_batch_summary.csv",
    }
    assert (tmp_path / "benchmark_cache_runs.csv").read_bytes() == cache_runs
    machine = json.loads((tmp_path / "benchmark_machine.json").read_text("utf-8"))
    assert set(machine) == {"cache", "batch"}


def test_unknown_measure_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sconosciuta"):
        benchmark.run_benchmarks("test", reports_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_csv_layout_and_formatting(
    orchestration: dict[str, list[Any]], tmp_path: Path
) -> None:
    benchmark.run_benchmarks("cache", reports_dir=tmp_path)
    with (tmp_path / "benchmark_cache_runs.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == benchmark.RUN_COLUMNS["cache"]
    assert rows[1][-2:] == ["1.5000", "true"]
    with (tmp_path / "benchmark_cache_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        assert tuple(next(csv.reader(handle))) == benchmark.SUMMARY_COLUMNS["cache"]
