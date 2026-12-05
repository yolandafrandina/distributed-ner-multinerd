"""Test di src.config."""

import re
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


def test_multinerd_tags_ids() -> None:
    tags = config.MULTINERD_TAGS
    assert len(tags) == 31
    assert (tags[0], tags[9], tags[10], tags[30]) == ("O", "B-BIO", "I-BIO", "I-VEHI")


def test_id2tag_excludes_only_bio() -> None:
    assert config.ID2TAG[9] == "O"
    assert config.ID2TAG[10] == "O"
    for i, tag in enumerate(config.MULTINERD_TAGS):
        if i not in (9, 10):
            assert config.ID2TAG[i] == tag


def test_entity_classes() -> None:
    assert len(config.ENTITY_CLASSES) == 14
    assert "BIO" not in config.ENTITY_CLASSES
    assert config.ENTITY_CLASSES[:3] == ("PER", "ORG", "LOC")


def test_baseline_choice_is_valid() -> None:
    assert config.LABEL_STYLE in config.LABEL_PROMPTS
    assert config.LABEL_LANGUAGE in config.LABEL_PROMPTS[config.LABEL_STYLE]
    assert config.BASELINE_THRESHOLD in config.THRESHOLD_GRID
    assert config.BASELINE_NAME == "baseline"


RELEASE_PREFIX = (
    "https://github.com/yolandafrandina/distributed-ner-multinerd/releases/download/"
)


def test_finetuned_threshold_is_in_grid() -> None:
    assert config.FINETUNED_THRESHOLD in config.THRESHOLD_GRID


@pytest.mark.parametrize(
    "value", [config.WEIGHTS_SHA256, config.METADATA_SHA256], ids=["weights", "meta"]
)
def test_release_sha256_is_64_lowercase_hex(value: str | None) -> None:
    assert value is not None
    assert re.fullmatch(r"[0-9a-f]{64}", value)


@pytest.mark.parametrize(
    ("url", "file_name"),
    [
        (config.WEIGHTS_URL, config.TRAINABLE_WEIGHTS_FILE),
        (config.METADATA_URL, config.TRAINING_METADATA_FILE),
    ],
    ids=["weights", "meta"],
)
def test_release_url_points_to_the_release_file(
    url: str | None, file_name: str
) -> None:
    assert url is not None
    assert url.startswith(RELEASE_PREFIX)
    assert url.endswith("/" + file_name)


def test_cache_and_worker_constants() -> None:
    assert config.BASE_THRESHOLD == min(config.THRESHOLD_GRID) == 0.20
    assert config.USE_CACHE is True
    assert config.CACHE_FORMAT_VERSION == 1
    assert config.WORKER_NUM_THREADS == 1


def test_model_names_are_the_two_existing_constants_in_order() -> None:
    assert config.MODEL_NAMES == (config.BASELINE_NAME, config.FINETUNED_NAME)
    assert config.MODEL_NAMES == ("baseline", "finetuned")
