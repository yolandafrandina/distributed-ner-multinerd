"""Coerenza dello snapshot in ``results/``: nessun modello, solo file."""

import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from src import benchmark, config
from src.benchmark import Row
from src.evaluator import write_comparison

RESULTS = Path(__file__).resolve().parents[1] / "results"
BASELINE_JSON = RESULTS / "metrics_baseline_test.json"
FINETUNED_JSON = RESULTS / "metrics_finetuned_test.json"


def test_comparison_is_reproduced_from_test_jsons(tmp_path: Path) -> None:
    """Il CSV di confronto si riottiene byte per byte dai due JSON di test."""
    written = write_comparison(BASELINE_JSON, FINETUNED_JSON, tmp_path)
    expected = (RESULTS / "comparison_test.csv").read_bytes()
    assert written.read_bytes() == expected


@pytest.mark.parametrize(
    ("path", "threshold"),
    [
        (BASELINE_JSON, config.BASELINE_THRESHOLD),
        (FINETUNED_JSON, config.FINETUNED_THRESHOLD),
    ],
)
def test_test_jsons_use_configured_thresholds(path: Path, threshold: float) -> None:
    """La soglia registrata nei report di test è quella di config."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["extra"]["threshold"] == threshold


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    ("name", "summarize"),
    [
        ("cache", benchmark.summarize_cache),
        ("speedup", benchmark.summarize_speedup),
        ("batch", benchmark.summarize_batch),
    ],
)
def test_summaries_are_reproduced_from_runs(
    name: str, summarize: Callable[[Sequence[Row]], list[Row]]
) -> None:
    """Ogni ``*_summary.csv`` si riottiene dai ``*_runs.csv`` con benchmark.py.

    I ``*_runs.csv`` sono arrotondati a 4 decimali mentre il riepilogo fu
    calcolato sui valori interi, quindi i numeri coincidono solo entro
    l'arrotondamento (il rapporto cold/warm lo amplifica: warm vale ~0.03 s).
    """
    runs = _read(RESULTS / config.BENCHMARK_RUNS_FILE_TEMPLATE.format(name=name))
    expected = _read(RESULTS / config.BENCHMARK_SUMMARY_FILE_TEMPLATE.format(name=name))
    actual = summarize(runs)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert list(want) == list(benchmark.SUMMARY_COLUMNS[name])
        assert got["config"] == want["config"]
        for column in benchmark.SUMMARY_COLUMNS[name][1:]:
            assert float(got[column]) == pytest.approx(
                float(want[column]), rel=5e-3, abs=1e-4
            ), column
