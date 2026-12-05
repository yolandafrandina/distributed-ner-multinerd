"""Test di src.multiprocess_engine (checkpoint reale in cache, solo validation)."""

import gc
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pytest
import torch
from gliner import GLiNER

from src import config, multiprocess_engine
from src.data_ingestion import (
    Sentence,
    build_subsets,
    download_split_files,
    load_splits,
)
from src.evaluator import AlignmentError
from src.model_wrapper import (
    LabelPromptError,
    ScoredSpan,
    load_model,
    predict_scored,
)
from src.multiprocess_engine import (
    EngineParameterError,
    ModelSpec,
    WorkerCrashError,
    merge_shards,
    predict_parallel,
    shard_bounds,
)
from src.trainer import load_finetuned

PROMPTS = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
THRESHOLD = 0.20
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


@pytest.fixture(scope="module")
def validation37(tmp_path_factory: pytest.TempPathFactory) -> list[Sentence]:
    files = download_split_files()
    splits = load_splits(
        {"validation": files["validation"]},
        cache_dir=tmp_path_factory.mktemp("cache"),
    )
    subset = build_subsets(splits, names=("validation",))["validation"]
    return subset[:N_SENTENCES]


def _reference(
    loader: Callable[[], GLiNER], sentences: list[Sentence]
) -> dict[int, list[ScoredSpan]]:
    """Predizione in-process a 1 thread; libera il modello prima dei worker."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = loader()
        result = predict_scored(model, sentences, PROMPTS, threshold=THRESHOLD)
    finally:
        torch.set_num_threads(previous)
    del model
    gc.collect()
    return result


@pytest.fixture(scope="module")
def baseline_reference(validation37: list[Sentence]) -> dict[int, list[ScoredSpan]]:
    return _reference(lambda: load_model(local_files_only=True), validation37)


@pytest.fixture(scope="module")
def finetuned_reference(validation37: list[Sentence]) -> dict[int, list[ScoredSpan]]:
    return _reference(lambda: load_finetuned(WEIGHTS_DIR), validation37)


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
    result = predict_parallel(
        validation37,
        PROMPTS,
        ModelSpec("baseline"),
        threshold=THRESHOLD,
        num_workers=num_workers,
    )
    assert result == baseline_reference
    assert list(result) == [s.index for s in validation37]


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
