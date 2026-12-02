"""Test dell'ambiente: librerie importabili e torch CPU."""

import importlib

import pytest


@pytest.mark.parametrize("name", ["torch", "gliner", "datasets", "seqeval"])
def test_library_importable(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_torch_is_cpu_build() -> None:
    import torch

    assert torch.version.cuda is None
