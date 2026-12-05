"""Test di src.pipeline: nessun modello reale, nessun test split, score sintetici."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import config, pipeline
from src.data_ingestion import Sentence, Span
from src.model_wrapper import ScoredSpan
from src.multiprocess_engine import ModelSpec

TOKENIZER_REV = "tokrev"


def _above(threshold: float) -> float:
    """Il float32 subito sopra la soglia, come double."""
    return float(np.nextafter(np.float32(threshold), np.float32(2)))


def _at(threshold: float) -> float:
    """Lo score uguale a float32(soglia): gliner lo esclude (confronto stretto)."""
    return float(np.float32(threshold))


# Gold: PER (0,1) nella frase 5, LOC (1,1) nella frase 2. Indici non crescenti.
SENTENCES = [
    Sentence("test", 5, ("Mario", "Rossi", "vive"), (Span(0, 1, "PER"),)),
    Sentence("test", 2, ("A", "Roma", "oggi"), (Span(1, 1, "LOC"),)),
]
# Baseline (0,75): PER appena sopra (tenuto), LOC esattamente float32(0,75)
# (escluso), ORG a 0,90 (falso positivo) -> TP 1, predette 2, gold 2: P=R=F1=0,5.
BASELINE_SCORED = {
    5: [ScoredSpan(0, 1, "PER", _above(0.75))],
    2: [ScoredSpan(1, 1, "LOC", _at(0.75)), ScoredSpan(2, 2, "ORG", 0.90)],
}
# Fine-tuned (0,55): PER a 0,90, LOC appena sopra (tenuto), ORG esattamente
# float32(0,55) (escluso) -> TP 2, predette 2, gold 2: P=R=F1=1.
FINETUNED_SCORED = {
    5: [ScoredSpan(0, 1, "PER", 0.90)],
    2: [ScoredSpan(1, 1, "LOC", _above(0.55)), ScoredSpan(2, 2, "ORG", _at(0.55))],
}
EXTRA_KEYS = [
    "model_id",
    "model_revision",
    "tokenizer_revision",
    "label_style",
    "language",
    "threshold",
    "flat_ner",
    "batch_size",
]


class Setup:
    """Sostituti dei collaboratori di ``pipeline``, con le chiamate registrate."""

    def __init__(self, tmp_path: Path) -> None:
        self.weights_dir = tmp_path / "weights"
        self.predict_calls: list[dict[str, Any]] = []
        self.download_calls: list[Path] = []
        self.split_calls: list[tuple[str, Any]] = []
        self.events: list[str] = []

    def predict_cached(
        self,
        sentences: list[Sentence],
        prompts: dict[str, str],
        spec: ModelSpec,
        **kwargs: Any,
    ) -> dict[int, list[ScoredSpan]]:
        self.events.append("predict_cached")
        self.predict_calls.append(
            {"sentences": sentences, "prompts": prompts, "spec": spec, **kwargs}
        )
        if spec.kind == config.BASELINE_NAME:
            return BASELINE_SCORED
        return FINETUNED_SCORED

    def download(self, dest: Path) -> Path:
        self.download_calls.append(dest)
        write_weights(dest)
        return dest / config.TRAINABLE_WEIGHTS_FILE


def write_weights(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / config.TRAINABLE_WEIGHTS_FILE).write_bytes(b"pesi finti")
    (folder / config.TRAINING_METADATA_FILE).write_text(
        json.dumps({"profile": "full", "weights_sha256": "x"}), encoding="utf-8"
    )


@pytest.fixture
def setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Setup:
    s = Setup(tmp_path)
    monkeypatch.setattr(pipeline, "predict_cached", s.predict_cached)
    monkeypatch.setattr(pipeline, "download_release_weights", s.download)

    def tokenizer_revision() -> str:
        s.events.append("tokenizer_revision")
        return TOKENIZER_REV

    monkeypatch.setattr(pipeline, "tokenizer_revision", tokenizer_revision)
    monkeypatch.setattr(
        pipeline, "ensure_model_files", lambda: s.events.append("ensure_model_files")
    )
    monkeypatch.setattr(
        pipeline,
        "download_split_files",
        lambda: {"test": Path("test.jsonl"), "validation": Path("val.jsonl")},
    )

    def load_splits(files: dict[str, Path]) -> str:
        s.split_calls.append(("load_splits", dict(files)))
        return "splits"

    def build_subsets(splits: str, **kwargs: Any) -> dict[str, list[Sentence]]:
        s.split_calls.append(("build_subsets", kwargs))
        return {"test": SENTENCES}

    monkeypatch.setattr(pipeline, "load_splits", load_splits)
    monkeypatch.setattr(pipeline, "build_subsets", build_subsets)
    return s


def _run(setup: Setup, out: Path, **kwargs: Any) -> tuple[Path, Path, Path]:
    return pipeline.run_evaluation(
        reports_dir=out,
        cache_dir=out / "cache",
        weights_dir=setup.weights_dir,
        **kwargs,
    )


def test_files_are_written_with_the_expected_names(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    out = tmp_path / "out"
    paths = _run(setup, out)
    assert paths == (
        out / "metrics_baseline_test.json",
        out / "metrics_finetuned_test.json",
        out / "comparison_test.csv",
    )
    assert all(p.is_file() for p in paths)


def test_thresholds_come_from_config_and_metrics_are_computed_by_hand(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    base_path, fine_path, comparison = _run(setup, tmp_path / "out")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    fine = json.loads(fine_path.read_text(encoding="utf-8"))
    assert (base["n_pred_entities"], base["n_gold_entities"]) == (2, 2)
    assert (base["micro"]["precision"], base["micro"]["recall"]) == (0.5, 0.5)
    assert base["micro"]["f1"] == 0.5
    assert (fine["n_pred_entities"], fine["n_gold_entities"]) == (2, 2)
    assert (fine["micro"]["precision"], fine["micro"]["recall"]) == (1.0, 1.0)
    assert fine["micro"]["f1"] == 1.0
    assert (base["model"], fine["model"]) == ("baseline", "finetuned")
    assert (base["split"], base["n_sentences"]) == ("test", 2)
    assert base["extra"]["threshold"] == config.BASELINE_THRESHOLD == 0.75
    assert fine["extra"]["threshold"] == config.FINETUNED_THRESHOLD == 0.55
    with comparison.open(encoding="utf-8", newline="") as handle:
        micro = next(csv.DictReader(handle))
    assert micro["row"] == "micro"
    assert micro["f1_baseline"] == "0.5000"
    assert micro["f1_finetuned"] == "1.0000"
    assert micro["delta_f1"] == "0.5000"


def test_a_threshold_changed_in_config_changes_the_result(
    monkeypatch: pytest.MonkeyPatch, setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    monkeypatch.setattr(config, "BASELINE_THRESHOLD", 0.95)
    monkeypatch.setattr(config, "FINETUNED_THRESHOLD", 0.95)
    base_path, fine_path, _ = _run(setup, tmp_path / "out")
    for path in (base_path, fine_path):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["n_pred_entities"] == 0
        assert data["extra"]["threshold"] == 0.95


def test_extra_has_the_f6_keys_and_the_finetuned_ones(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    base_path, fine_path, _ = _run(setup, tmp_path / "out")
    base = json.loads(base_path.read_text(encoding="utf-8"))["extra"]
    fine = json.loads(fine_path.read_text(encoding="utf-8"))["extra"]
    assert list(base) == EXTRA_KEYS
    assert list(fine) == [*EXTRA_KEYS, "weights_sha256", "profile"]
    assert base["tokenizer_revision"] == TOKENIZER_REV
    assert (base["label_style"], base["language"]) == ("simple", "en")
    assert (base["flat_ner"], base["batch_size"]) == ("true", 8)
    assert fine["profile"] == "full"
    assert len(fine["weights_sha256"]) == 64


@pytest.mark.parametrize(
    ("num_workers", "use_cache"), [(1, True), (1, False), (4, True), (4, False)]
)
def test_reports_are_identical_byte_for_byte(
    setup: Setup, tmp_path: Path, num_workers: int, use_cache: bool
) -> None:
    write_weights(setup.weights_dir)
    reference = _run(setup, tmp_path / "reference", num_workers=2, use_cache=True)
    paths = _run(setup, tmp_path / "out", num_workers=num_workers, use_cache=use_cache)
    for got, want in zip(paths, reference, strict=True):
        assert got.read_bytes() == want.read_bytes()
    for call in setup.predict_calls[-2:]:
        assert call["num_workers"] == num_workers
        assert call["use_cache"] is use_cache


def test_prediction_is_requested_once_per_model_at_the_base_threshold(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    _run(setup, tmp_path / "out")
    assert [c["spec"] for c in setup.predict_calls] == [
        ModelSpec(config.BASELINE_NAME),
        ModelSpec(config.FINETUNED_NAME, setup.weights_dir),
    ]
    for call in setup.predict_calls:
        assert call["threshold"] == config.BASE_THRESHOLD
        assert call["sentences"] == SENTENCES
        assert call["prompts"] == config.LABEL_PROMPTS["simple"]["en"]
        assert call["cache_dir"] == tmp_path / "out" / "cache"


def test_defaults_come_from_config(setup: Setup, tmp_path: Path) -> None:
    write_weights(setup.weights_dir)
    out = tmp_path / "out"
    pipeline.run_evaluation(
        reports_dir=out, cache_dir=out, weights_dir=setup.weights_dir
    )
    assert setup.predict_calls[0]["num_workers"] == config.NUM_WORKERS
    assert setup.predict_calls[0]["use_cache"] is config.USE_CACHE


def test_only_the_test_split_is_loaded(setup: Setup, tmp_path: Path) -> None:
    write_weights(setup.weights_dir)
    _run(setup, tmp_path / "out")
    assert setup.split_calls == [
        ("load_splits", {"test": Path("test.jsonl")}),
        ("build_subsets", {"names": ("test",)}),
    ]


def test_weights_are_downloaded_only_when_the_metadata_is_missing(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    _run(setup, tmp_path / "one")
    assert setup.download_calls == []
    (setup.weights_dir / config.TRAINING_METADATA_FILE).unlink()
    _run(setup, tmp_path / "two")
    assert setup.download_calls == [setup.weights_dir]


def test_evaluate_sentences_uses_the_split_of_the_sentences(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    validation = [Sentence("validation", s.index, s.tokens, s.spans) for s in SENTENCES]
    paths = pipeline._evaluate_sentences(
        validation,
        num_workers=1,
        use_cache=False,
        reports_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        weights_dir=setup.weights_dir,
    )
    assert [p.name for p in paths] == [
        "metrics_baseline_validation.json",
        "metrics_finetuned_validation.json",
        "comparison_validation.csv",
    ]


def test_model_files_are_ensured_before_tokenizer_revision_and_workers(
    setup: Setup, tmp_path: Path
) -> None:
    write_weights(setup.weights_dir)
    _run(setup, tmp_path / "out")
    assert setup.events[0] == "ensure_model_files"
    assert setup.events.count("ensure_model_files") == 1
    assert setup.events.index("ensure_model_files") < setup.events.index(
        "tokenizer_revision"
    )
    assert setup.events.index("ensure_model_files") < setup.events.index(
        "predict_cached"
    )
