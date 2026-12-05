"""Test di src.multiprocess_engine (checkpoint reale in cache, solo validation)."""

import gc
import os
import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, get_args, get_type_hints

import pytest
import torch
from conftest import SharedModel
from gliner import GLiNER

from src import config, multiprocess_engine
from src.data_ingestion import Sentence
from src.evaluator import AlignmentError
from src.model_wrapper import LabelPromptError, ScoredSpan
from src.multiprocess_engine import (
    EngineParameterError,
    ModelSpec,
    ShardStats,
    WorkerCrashError,
    merge_shards,
    predict_parallel,
    predict_parallel_with_stats,
    shard_bounds,
)
from src.trainer import load_finetuned

PROMPTS = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
THRESHOLD = config.BASE_THRESHOLD
N_SENTENCES = 37  # 5 batch da 8, l'ultimo parziale
WEIGHTS_DIR = config.TRAIN_PROFILES["full"].output_dir
FAILURE_TIMEOUT_SECONDS = 120


def _sentences(indices: list[int]) -> list[Sentence]:
    return [Sentence("validation", i, ("Mario", "Rossi"), ()) for i in indices]


def _span(start: int) -> ScoredSpan:
    return ScoredSpan(start, start, "PER", 0.5)


# --- sharding ---


@pytest.mark.parametrize(
    ("n", "num_workers", "batch_size", "expected"),
    [
        (200, 2, 8, [(0, 104), (104, 200)]),
        (200, 4, 8, [(0, 56), (56, 104), (104, 152), (152, 200)]),
        (17, 4, 8, [(0, 8), (8, 16), (16, 17)]),
        (5, 4, 8, [(0, 5)]),
        (0, 4, 8, []),
    ],
)
def test_shard_bounds_expected(
    n: int, num_workers: int, batch_size: int, expected: list[tuple[int, int]]
) -> None:
    assert shard_bounds(n, num_workers, batch_size) == expected


@pytest.mark.parametrize(
    ("n", "num_workers", "batch_size"),
    [
        pytest.param(1, 4, 8, id="una-frase"),
        pytest.param(8, 4, 8, id="un-batch-esatto"),
        pytest.param(32, 4, 8, id="un-batch-per-worker"),
        pytest.param(33, 4, 8, id="un-batch-per-worker-piu-una-frase"),
        pytest.param(37, 1, 8, id="un-solo-worker"),
    ],
)
def test_shard_bounds_properties(n: int, num_workers: int, batch_size: int) -> None:
    bounds = shard_bounds(n, num_workers, batch_size)
    n_batches = -(-n // batch_size)
    assert len(bounds) == min(num_workers, n_batches)
    assert bounds[0][0] == 0
    assert bounds[-1][1] == n
    # contigui e disgiunti, quindi l'unione è range(n)
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
    assert all(start < end for start, end in bounds)
    assert [i for start, end in bounds for i in range(start, end)] == list(range(n))
    assert all(start % batch_size == 0 for start, _ in bounds)
    batches = [-(-(end - start) // batch_size) for start, end in bounds]
    assert max(batches) - min(batches) <= 1


@pytest.mark.parametrize(
    ("num_workers", "batch_size"),
    [(0, 8), (config.MAX_WORKERS + 1, 8), (-1, 8), (2, 0)],
)
def test_invalid_parameters_raise(num_workers: int, batch_size: int) -> None:
    with pytest.raises(EngineParameterError):
        shard_bounds(10, num_workers, batch_size)
    with pytest.raises(EngineParameterError):
        predict_parallel(
            _sentences([0]),
            PROMPTS,
            ModelSpec("baseline"),
            threshold=THRESHOLD,
            batch_size=batch_size,
            num_workers=num_workers,
        )


# --- fan-in ---


def test_merge_follows_input_order_with_non_increasing_indices() -> None:
    sentences = _sentences([30, 5, 17, 2, 99])
    bounds = [(0, 3), (3, 5)]
    # lo shard più a destra finisce per primo: l'ordine non dipende da chi arriva
    results = [
        {17: [_span(3)], 30: [_span(0)], 5: [_span(1)]},
        {99: [_span(4)], 2: [_span(2)]},
    ]
    merged = merge_shards(sentences, bounds, results)
    assert list(merged) == [30, 5, 17, 2, 99]
    assert merged[2] == [_span(2)]
    assert merged[99] == [_span(4)]


@pytest.mark.parametrize(
    ("results", "message"),
    [
        pytest.param(
            [{1: [], 2: []}, {3: []}],
            r"\[2, 4\): indici mancanti \[4\]$",
            id="mancante",
        ),
        pytest.param(
            [{1: [], 2: [], 9: []}, {3: [], 4: []}],
            r"\[0, 2\): indici in più \[9\]$",
            id="in-piu",
        ),
        pytest.param(
            [{1: [], 2: []}, {3: [], 4: [], 1: []}],
            r"\[2, 4\): indici in più \[1\]$",
            id="di-un-altro-shard",
        ),
        pytest.param([{1: [], 2: []}], r"1 risultati per 2 shard", id="shard-mancante"),
    ],
)
def test_merge_misaligned_raises(
    results: list[dict[int, list[ScoredSpan]]], message: str
) -> None:
    with pytest.raises(AlignmentError, match=message):
        merge_shards(_sentences([1, 2, 3, 4]), [(0, 2), (2, 4)], results)


def test_merge_duplicate_indices_raise() -> None:
    sentences = _sentences([1, 2, 2, 3])
    results = [{1: [], 2: []}, {2: [], 3: []}]
    with pytest.raises(AlignmentError):
        merge_shards(sentences, [(0, 2), (2, 4)], results)


# --- coordinatore, senza processi ---


@pytest.fixture
def no_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("avviato un processo")

    monkeypatch.setattr(multiprocess_engine, "ProcessPoolExecutor", forbidden)


def test_invalid_prompts_raise_before_starting_processes(
    no_processes: None,
) -> None:
    prompts = {code: prompt for code, prompt in PROMPTS.items() if code != "PER"}
    with pytest.raises(LabelPromptError):
        predict_parallel(
            _sentences([0, 1]),
            prompts,
            ModelSpec("baseline"),
            threshold=THRESHOLD,
            num_workers=2,
        )


def test_duplicate_indices_raise_before_starting_processes(
    no_processes: None,
) -> None:
    with pytest.raises(AlignmentError):
        predict_parallel(
            _sentences([4, 4]),
            PROMPTS,
            ModelSpec("baseline"),
            threshold=THRESHOLD,
            num_workers=2,
        )


def test_missing_weights_dir_raises_before_starting_processes(
    no_processes: None, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        predict_parallel(
            _sentences([0]),
            PROMPTS,
            ModelSpec("finetuned", tmp_path / "assente"),
            threshold=THRESHOLD,
        )


def test_empty_input_returns_empty_without_processes(no_processes: None) -> None:
    result = predict_parallel(
        [], PROMPTS, ModelSpec("baseline"), threshold=THRESHOLD, num_workers=4
    )
    assert result == {}


@pytest.mark.parametrize(
    ("kind", "weights_dir"),
    [
        ("baseline", Path("x")),
        ("finetuned", None),
        ("altro", None),
    ],
)
def test_model_spec_inconsistent_raises(kind: Any, weights_dir: Path | None) -> None:
    with pytest.raises(EngineParameterError):
        ModelSpec(kind, weights_dir)


# --- con il modello ---


@pytest.fixture(scope="module", autouse=True)
def release_shared_model(shared_model: SharedModel) -> None:
    """Libera il modello condiviso: i worker occupano circa 3,6 GiB ciascuno."""
    shared_model.stop_keeping()


@pytest.fixture(scope="module")
def finetuned_reference(
    validation37: list[Sentence],
    reference_predictions: Callable[[GLiNER, Sequence[Sentence]], dict],
) -> dict[int, list[ScoredSpan]]:
    model = load_finetuned(WEIGHTS_DIR)
    try:
        return reference_predictions(model, validation37)
    finally:
        del model
        gc.collect()


def test_fixture_has_non_increasing_indices_and_spans(
    validation37: list[Sentence], baseline_reference: dict[int, list[ScoredSpan]]
) -> None:
    indices = [s.index for s in validation37]
    assert len(indices) == N_SENTENCES
    assert indices != sorted(indices)
    assert any(baseline_reference.values())


@pytest.mark.parametrize("num_workers", [1, 2, 4])
def test_baseline_matches_in_process_reference(
    validation37: list[Sentence],
    baseline_reference: dict[int, list[ScoredSpan]],
    num_workers: int,
) -> None:
    result, stats = predict_parallel_with_stats(
        validation37,
        PROMPTS,
        ModelSpec(config.BASELINE_NAME),
        threshold=THRESHOLD,
        num_workers=num_workers,
    )
    assert result == baseline_reference
    assert list(result) == [s.index for s in validation37]
    # 37 frasi = 5 batch: con 1, 2 o 4 worker ci sono tanti shard quanti worker
    assert len(stats) == num_workers
    assert all(isinstance(s, ShardStats) for s in stats)
    assert [s.shard for s in stats] == list(range(num_workers))
    bounds = shard_bounds(N_SENTENCES, num_workers)
    assert [(s.start, s.stop) for s in stats] == bounds
    assert stats[0].start == 0
    assert stats[-1].stop == N_SENTENCES
    assert all(a.stop == b.start for a, b in zip(stats, stats[1:], strict=False))
    assert len({s.pid for s in stats}) == num_workers
    assert os.getpid() not in {s.pid for s in stats}
    assert all(s.predict_seconds > 0 for s in stats)


def test_finetuned_matches_in_process_reference(
    validation37: list[Sentence],
    finetuned_reference: dict[int, list[ScoredSpan]],
) -> None:
    result = predict_parallel(
        validation37,
        PROMPTS,
        ModelSpec("finetuned", WEIGHTS_DIR),
        threshold=THRESHOLD,
        num_workers=2,
    )
    assert result == finetuned_reference
    assert list(result) == [s.index for s in validation37]


def test_worker_load_failure_reaches_the_caller_in_bounded_time(
    validation37: list[Sentence], tmp_path: Path
) -> None:
    shutil.copy(WEIGHTS_DIR / config.TRAINING_METADATA_FILE, tmp_path)
    (tmp_path / config.TRAINABLE_WEIGHTS_FILE).write_bytes(b"pesi alterati")
    spec = ModelSpec("finetuned", tmp_path)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as guard:
        future = guard.submit(
            predict_parallel,
            validation37[:8],
            PROMPTS,
            spec,
            threshold=THRESHOLD,
            num_workers=2,
        )
        with pytest.raises(WorkerCrashError) as caught:
            future.result(timeout=FAILURE_TIMEOUT_SECONDS)
    assert isinstance(caught.value.__cause__, BrokenProcessPool)
    assert time.perf_counter() - start < FAILURE_TIMEOUT_SECONDS


def test_worker_threads_come_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(config, "WORKER_NUM_THREADS", 3)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(multiprocess_engine, "load_model", lambda **_: "modello")
    monkeypatch.setattr(multiprocess_engine, "seed_everything", lambda: None)
    monkeypatch.setattr(multiprocess_engine, "_MODEL", None)
    multiprocess_engine._init_worker(ModelSpec("baseline"))
    assert calls == [3]


def test_model_spec_kinds_are_the_config_model_names() -> None:
    kinds = get_args(get_type_hints(ModelSpec)["kind"])
    assert kinds == config.MODEL_NAMES
