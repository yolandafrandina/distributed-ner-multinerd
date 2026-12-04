"""Test di src.data_ingestion (fixture piccole, nessuna rete)."""

import json
from pathlib import Path

import numpy as np
import pytest
from datasets import DatasetDict
from seqeval.scheme import IOB2, Entities

from src import config
from src.data_ingestion import (
    InvalidTagSequenceError,
    SamplingError,
    Sentence,
    Span,
    build_sentence,
    build_subsets,
    load_splits,
    sample_with_class_minimum,
    tags_to_spans,
    to_gliner_example,
)

FIXTURES = Path(__file__).parent / "fixtures" / "multinerd_mini"
FILES = {name: FIXTURES / f"{name}.jsonl" for name in ("train", "validation", "test")}
SIZES = {"train": 12, "validation": 5, "test": 6}
MINIMUM = 2


@pytest.fixture
def splits(tmp_path_factory: pytest.TempPathFactory) -> DatasetDict:
    # Cartella corta: su Windows datasets crea un lock il cui nome ripete il
    # percorso della cache, e con nomi di test lunghi supera i 255 caratteri.
    return load_splits(FILES, cache_dir=tmp_path_factory.mktemp("c"))


def _rows(name: str) -> list[dict]:
    lines = FILES[name].read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _class_sets(splits: DatasetDict) -> list[frozenset[str]]:
    return [
        frozenset(s.label for s in tags_to_spans(tags))
        for tags in splits["train"]["ner_tags"]
    ]


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ([1, 2, 0, 5], (Span(0, 1, "PER"), Span(3, 3, "LOC"))),
        ([1, 1], (Span(0, 0, "PER"), Span(1, 1, "PER"))),
        ([0, 27, 28], (Span(1, 2, "TIME"),)),
        ([9, 10, 1], (Span(2, 2, "PER"),)),
        ([0, 0, 0], ()),
        ([5], (Span(0, 0, "LOC"),)),
    ],
)
def test_tags_to_spans_valid(tags: list[int], expected: tuple[Span, ...]) -> None:
    assert tags_to_spans(tags) == expected


@pytest.mark.parametrize(
    "tags", [[2], [0, 2], [1, 6], [0, 31], [-1]], ids=lambda t: str(t)
)
def test_tags_to_spans_invalid(tags: list[int]) -> None:
    with pytest.raises(InvalidTagSequenceError):
        tags_to_spans(tags)


def test_tags_to_spans_matches_seqeval(splits: DatasetDict) -> None:
    checked = 0
    for name in splits:
        for tags in splits[name]["ner_tags"]:
            names = [config.ID2TAG[t] for t in tags]
            oracle = {
                (e.start, e.end - 1, e.tag) for e in Entities([names], IOB2).entities[0]
            }
            assert set(tags_to_spans(tags)) == oracle
            checked += 1
    assert checked == 43 + 12 + 12


def test_build_sentence_error_has_split_and_index() -> None:
    with pytest.raises(InvalidTagSequenceError, match=r"validation\[7\]"):
        build_sentence("validation", 7, ["a", "b"], [0, 2])


def test_load_splits(tmp_path: Path) -> None:
    splits = load_splits(FILES, cache_dir=tmp_path)
    assert set(splits) == {"train", "validation", "test"}
    assert [len(splits[n]) for n in ("train", "validation", "test")] == [43, 12, 12]
    assert splits["test"][0]["tokens"] == _rows("test")[0]["tokens"]


def test_build_subsets_deterministic(splits: DatasetDict) -> None:
    first = build_subsets(splits, SIZES, MINIMUM, seed=42)
    assert first == build_subsets(splits, SIZES, MINIMUM, seed=42)


def test_build_subsets_seed_changes_train(splits: DatasetDict) -> None:
    first = build_subsets(splits, SIZES, MINIMUM, seed=42)["train"]
    other = build_subsets(splits, SIZES, MINIMUM, seed=7)["train"]
    assert [s.index for s in other] != [s.index for s in first]


def test_class_minimum_respected_where_plain_prefix_fails(
    splits: DatasetDict,
) -> None:
    class_sets = _class_sets(splits)
    n = SIZES["train"]
    prefix = np.random.default_rng(42).permutation(len(class_sets))[:n]

    def counts(indices: list[int]) -> dict[str, int]:
        out = dict.fromkeys(config.ENTITY_CLASSES, 0)
        for i in indices:
            for cls in class_sets[i]:
                out[cls] += 1
        return out

    assert min(counts([int(i) for i in prefix]).values()) < MINIMUM
    chosen = sample_with_class_minimum(class_sets, n, MINIMUM, 42)
    assert len(chosen) == n
    assert len(set(chosen)) == n
    present = {c for classes in class_sets for c in classes}
    assert all(v >= MINIMUM for c, v in counts(chosen).items() if c in present)


@pytest.mark.parametrize(
    ("n", "minimum"),
    [(20, 3), (3, 2)],
    ids=["classe-troppo-rara", "quote-oltre-n"],
)
def test_sampling_error(splits: DatasetDict, n: int, minimum: int) -> None:
    with pytest.raises(SamplingError):
        sample_with_class_minimum(_class_sets(splits), n, minimum, 42)


def test_test_subset_matches_fixture_rows(splits: DatasetDict) -> None:
    rows = _rows("test")
    subset = build_subsets(splits, SIZES, MINIMUM, seed=42)["test"]
    assert len(subset) == SIZES["test"]
    for sentence in subset:
        assert sentence.split == "test"
        assert sentence.tokens == tuple(rows[sentence.index]["tokens"])


def test_validation_and_test_are_permutation_prefix(splits: DatasetDict) -> None:
    subsets = build_subsets(splits, SIZES, MINIMUM, seed=42)
    for name in ("validation", "test"):
        perm = np.random.default_rng(42).permutation(len(splits[name]))
        expected = [int(i) for i in perm[: SIZES[name]]]
        assert [s.index for s in subsets[name]] == expected


def test_to_gliner_example_format() -> None:
    sentence = Sentence(
        "train",
        0,
        ("Mario", "Rossi", "a", "Roma"),
        (Span(0, 1, "PER"), Span(3, 3, "LOC")),
    )
    names = {"PER": "persona", "LOC": "luogo"}
    assert to_gliner_example(sentence, names) == {
        "tokenized_text": ["Mario", "Rossi", "a", "Roma"],
        "ner": [[0, 1, "persona"], [3, 3, "luogo"]],
        "ner_labels": ["persona", "luogo"],
    }


def test_to_gliner_example_fixes_all_labels_in_prediction_order() -> None:
    prompts = config.LABEL_PROMPTS["simple"]["en"]
    sentence = Sentence("train", 0, ("Roma",), (Span(0, 0, "LOC"),))
    example = to_gliner_example(sentence, prompts)
    assert example["ner_labels"] == [prompts[c] for c in config.ENTITY_CLASSES]
    assert len(example["ner_labels"]) == 14


def test_to_gliner_example_missing_label() -> None:
    sentence = Sentence("train", 0, ("Roma",), (Span(0, 0, "LOC"),))
    with pytest.raises(KeyError):
        to_gliner_example(sentence, {"PER": "persona"})


def test_build_subsets_reads_only_requested_splits(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    files = {k: v for k, v in FILES.items() if k != "test"}
    splits = load_splits(files, cache_dir=tmp_path_factory.mktemp("c"))
    subsets = build_subsets(splits, SIZES, MINIMUM, 42, names=("train", "validation"))
    assert list(subsets) == ["train", "validation"]
    assert [len(s) for s in subsets.values()] == [12, 5]
