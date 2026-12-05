"""Fixture condivise tra i moduli di test (checkpoint reale, solo validation)."""

import gc
from collections.abc import Callable, Sequence

import pytest
import torch
from gliner import GLiNER

from src import config
from src.data_ingestion import (
    Sentence,
    build_subsets,
    download_split_files,
    load_splits,
)
from src.model_wrapper import ScoredSpan, load_model, predict_scored

N_SENTENCES = 37  # 5 batch da 8, l'ultimo parziale

Predictions = dict[int, list[ScoredSpan]]


class SharedModel:
    """Modello base caricato una volta per sessione, rilasciabile prima dei worker.

    Nessun test lo modifica (``test_predict_scored_calls_eval`` lo rimette in eval).
    Il motore avvia fino a 4 processi da circa 3,6 GiB: i test del motore
    chiamano ``stop_keeping`` per liberare la memoria prima di avviarli.
    """

    def __init__(self) -> None:
        self._model: GLiNER | None = None
        self._keep = True

    def get(self) -> GLiNER:
        """Il modello, caricato al primo uso."""
        if self._model is None:
            self._model = load_model(local_files_only=True)
        return self._model

    def done(self) -> None:
        """Rilascia il modello se non lo si deve più tenere."""
        if not self._keep:
            self.release()

    def release(self) -> None:
        """Libera il modello."""
        self._model = None
        gc.collect()

    def stop_keeping(self) -> None:
        """Libera il modello e non lo tiene più dopo gli usi successivi."""
        self._keep = False
        self.release()


@pytest.fixture(scope="session")
def shared_model() -> SharedModel:
    return SharedModel()


@pytest.fixture(scope="session")
def validation37(tmp_path_factory: pytest.TempPathFactory) -> list[Sentence]:
    files = download_split_files()
    splits = load_splits(
        {"validation": files["validation"]},
        cache_dir=tmp_path_factory.mktemp("cache"),
    )
    subset = build_subsets(splits, names=("validation",))["validation"]
    return subset[:N_SENTENCES]


@pytest.fixture(scope="session")
def reference_predictions() -> Callable[[GLiNER, Sequence[Sentence]], Predictions]:
    """Predizione in-process a 1 thread con i prompt e la soglia di ``config``."""
    prompts = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]

    def reference(model: GLiNER, sentences: Sequence[Sentence]) -> Predictions:
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return predict_scored(
                model, sentences, prompts, threshold=config.BASE_THRESHOLD
            )
        finally:
            torch.set_num_threads(previous)

    return reference


@pytest.fixture(scope="session")
def baseline_reference(
    validation37: list[Sentence],
    shared_model: SharedModel,
    reference_predictions: Callable[[GLiNER, Sequence[Sentence]], Predictions],
) -> Predictions:
    """Predizione di riferimento della baseline (modello condiviso)."""
    result = reference_predictions(shared_model.get(), validation37)
    shared_model.done()
    return result
