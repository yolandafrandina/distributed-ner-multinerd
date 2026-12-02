"""Test di src.config."""

from pathlib import Path

import pytest

from src import config

GITIGNORE = config.PROJECT_ROOT / ".gitignore"


def test_seed() -> None:
    assert config.SEED == 42


def test_project_root_contains_pyproject() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()


@pytest.mark.parametrize(
    "path", [config.CACHE_DIR, config.MODELS_DIR, config.REPORTS_DIR]
)
def test_dir_is_absolute_child_of_root(path: Path) -> None:
    assert path.is_absolute()
    assert path.parent == config.PROJECT_ROOT


@pytest.mark.parametrize(
    "path", [config.CACHE_DIR, config.MODELS_DIR, config.REPORTS_DIR]
)
def test_dir_is_gitignored(path: Path) -> None:
    lines = GITIGNORE.read_text(encoding="utf-8").splitlines()
    assert lines.count(f"{path.name}/") == 1
