"""Fixture condivise tra i moduli di test (checkpoint reale, solo validation)."""

import gc

import pytest
import torch

from src import config
from src.data_ingestion import (
    Sentence,
    build_subsets,
    download_split_files,
    load_splits,
)
from src.model_wrapper import ScoredSpan, load_model, predict_scored

N_SENTENCES = 37  # 5 batch da 8, l'ultimo parziale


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
def baseline_reference(validation37: list[Sentence]) -> dict[int, list[ScoredSpan]]:
    """Predizione in-process a 1 thread; libera il modello prima dei worker."""
    prompts = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = load_model(local_files_only=True)
        result = predict_scored(model, validation37, prompts, threshold=0.20)
    finally:
        torch.set_num_threads(previous)
    del model
    gc.collect()
    return result
