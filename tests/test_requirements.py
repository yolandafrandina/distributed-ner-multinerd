"""Test di coerenza fra requirements.txt e uv.lock."""

import shutil
import subprocess

import pytest

from src import config

COMMAND = [
    "uv",
    "export",
    "--frozen",
    "--format",
    "requirements.txt",
    "--no-dev",
    "--no-emit-project",
]


def _strip_header(text: str) -> str:
    """Normalizza i fine riga e rimuove il blocco iniziale di commenti.

    Args:
        text: contenuto di un requirements.txt.

    Returns:
        Il testo con fine riga LF, senza le righe consecutive che iniziano con
        "#" a partire dalla prima riga.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    start = 0
    while start < len(lines) and lines[start].startswith("#"):
        start += 1
    return "\n".join(lines[start:])


def test_requirements_matches_lock() -> None:
    """Verifica che requirements.txt corrisponda all'export di uv.lock.

    L'intestazione iniziale di commenti è esclusa dal confronto perché contiene
    la riga di comando usata per generare il file, che differisce per il solo
    flag -o (e --frozen). Il resto del file va confrontato identico.
    """
    if shutil.which("uv") is None:
        pytest.fail("uv non trovato nel PATH: impossibile verificare requirements.txt")
    result = subprocess.run(
        COMMAND, cwd=config.PROJECT_ROOT, capture_output=True, check=True
    )
    expected = result.stdout.decode("utf-8")
    actual = (config.PROJECT_ROOT / "requirements.txt").read_bytes().decode("utf-8")
    assert _strip_header(actual) == _strip_header(expected)
