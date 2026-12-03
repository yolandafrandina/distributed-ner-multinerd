"""Test dell'ambiente: librerie importabili e torch CPU."""

import importlib
from pathlib import Path

import pytest


@pytest.mark.parametrize("name", ["torch", "gliner", "datasets", "seqeval"])
def test_library_importable(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_torch_is_cpu_build() -> None:
    import torch

    assert torch.version.cuda is None


@pytest.mark.parametrize(
    "text",
    [
        "Giuseppe Garibaldi sbarcò a Marsala nel 1860.",
        "La Ferrari ha presentato a Maranello la nuova vettura.",
    ],
)
def test_encoder_tokenizer_loads_and_tokenizes(text: str) -> None:
    """Il tokenizer dell'encoder si carica come fa gliner e produce id validi."""
    from transformers import AutoTokenizer

    from src.config import ENCODER_NAME

    # Stessa chiamata di gliner/model.py:1408-1412 (ramo senza tokenizer_config).
    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_NAME, cache_dir=None, local_files_only=False
    )
    ids = tokenizer(text)["input_ids"]

    assert len(ids) > 2
    assert tokenizer.unk_token_id is not None
    assert set(ids) != {tokenizer.unk_token_id}
    assert sum(i == tokenizer.unk_token_id for i in ids) < len(ids) / 2


def test_gliner_training_arguments_setup_device(tmp_path: Path) -> None:
    """I TrainingArguments di gliner configurano il dispositivo (serve accelerate).

    L'accesso a `.device` esegue `_setup_devices` (transformers/training_args.py:
    1808-1814), che solleva ImportError se accelerate manca. Nessun modello e
    nessuna rete: si usa solo la classe di gliner/training/trainer.py:51.
    """
    import torch
    from gliner.training import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        use_cpu=True,
        report_to="none",
    )

    assert args.device == torch.device("cpu")
    assert args.report_to == []
    assert not (tmp_path / "out").exists()
