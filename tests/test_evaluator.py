"""Test di src.evaluator (valori attesi calcolati a mano, nessuna rete)."""

import csv
import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path

import pytest

from src import config, evaluator
from src.data_ingestion import Sentence, Span, build_sentence, tags_to_spans
from src.evaluator import (
    AlignmentError,
    EmptyGroundTruthError,
    EvaluationResult,
    IncompatibleReportsError,
    InvalidSpanError,
    MalformedReportError,
    Metrics,
    UnknownModelError,
    evaluate,
    save_report,
    spans_to_tags,
    write_comparison,
)

FIXTURES = Path(__file__).parent / "fixtures" / "multinerd_mini"
SPLITS = ("train", "validation", "test")


def _sentence(
    index: int, n_tokens: int, spans: Sequence[Span], split: str = "test"
) -> Sentence:
    tokens = tuple(f"t{i}" for i in range(n_tokens))
    return Sentence(split, index, tokens, tuple(spans))


def _evaluate(
    sentences: Sequence[Sentence], predictions: Mapping[int, Sequence[Span]]
) -> EvaluationResult:
    # Con zero_division=0 non deve uscire alcun warning (D37).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return evaluate(sentences, predictions)


def _check(m: Metrics, p: float, r: float, f1: float, support: int) -> None:
    assert (m.precision, m.recall, m.f1) == pytest.approx((p, r, f1))
    assert m.support == support
    assert isinstance(m.precision, float)
    assert isinstance(m.support, int)


# Caso misto (e): PER tp2 pred2 true2; LOC tp0 pred2 true1; ORG tp1 pred1 true1.
MIXED_SENTENCES = [
    _sentence(0, 5, [Span(0, 1, "PER"), Span(3, 3, "LOC")]),
    _sentence(1, 4, [Span(0, 0, "PER"), Span(2, 3, "ORG")]),
]
MIXED_PREDICTIONS = {
    0: [Span(0, 1, "PER"), Span(4, 4, "LOC")],
    1: [Span(0, 0, "PER"), Span(1, 1, "LOC"), Span(2, 3, "ORG")],
}


@pytest.mark.parametrize(
    ("spans", "n_tokens", "expected"),
    [
        ([], 3, ["O", "O", "O"]),
        (
            [Span(0, 1, "PER"), Span(3, 3, "LOC")],
            4,
            ["B-PER", "I-PER", "O", "B-LOC"],
        ),
        ([Span(0, 0, "PER"), Span(1, 1, "PER")], 2, ["B-PER", "B-PER"]),
    ],
)
def test_spans_to_tags_valid(
    spans: list[Span], n_tokens: int, expected: list[str]
) -> None:
    assert spans_to_tags(spans, n_tokens) == expected


@pytest.mark.parametrize(
    "spans",
    [
        [Span(2, 1, "PER")],
        [Span(-1, 1, "PER")],
        [Span(0, 4, "PER")],
        [Span(0, 0, "BIO")],
        [Span(0, 0, "per")],
        [Span(0, 1, "PER"), Span(1, 2, "LOC")],
        [Span(0, 1, "PER"), Span(0, 1, "PER")],
    ],
    ids=[
        "start>end",
        "start<0",
        "end=n_tokens",
        "BIO",
        "minuscolo",
        "sovrapposti",
        "duplicato",
    ],
)
def test_spans_to_tags_invalid(spans: list[Span]) -> None:
    with pytest.raises(InvalidSpanError):
        spans_to_tags(spans, 4)


def test_spans_to_tags_round_trip_on_fixtures() -> None:
    checked = 0
    for name in SPLITS:
        for line in (FIXTURES / f"{name}.jsonl").read_text("utf-8").splitlines():
            ids = json.loads(line)["ner_tags"]
            expected = [config.ID2TAG[i] for i in ids]
            assert spans_to_tags(tags_to_spans(ids), len(ids)) == expected
            checked += 1
    assert checked == 67


@pytest.mark.parametrize(
    ("gold", "pred", "per_class", "micro", "macro", "n_pred", "macro_classes"),
    [
        (
            [Span(0, 1, "PER")],
            [Span(0, 1, "PER")],
            {"PER": (1.0, 1.0, 1.0, 1)},
            (1.0, 1.0, 1.0, 1),
            (1.0, 1.0, 1.0, 1),
            1,
            ("PER",),
        ),
        (
            [Span(0, 1, "PER")],
            [Span(0, 0, "PER")],
            {"PER": (0.0, 0.0, 0.0, 1)},
            (0.0, 0.0, 0.0, 1),
            (0.0, 0.0, 0.0, 1),
            1,
            ("PER",),
        ),
        (
            [Span(0, 0, "PER")],
            [Span(0, 0, "LOC")],
            {"PER": (0.0, 0.0, 0.0, 1), "LOC": (0.0, 0.0, 0.0, 0)},
            (0.0, 0.0, 0.0, 1),
            (0.0, 0.0, 0.0, 1),
            1,
            ("LOC", "PER"),
        ),
        (
            [Span(0, 0, "PER"), Span(1, 1, "PER")],
            [Span(0, 1, "PER")],
            {"PER": (0.0, 0.0, 0.0, 2)},
            (0.0, 0.0, 0.0, 2),
            (0.0, 0.0, 0.0, 2),
            1,
            ("PER",),
        ),
    ],
    ids=["match", "confine", "tipo", "adiacenti"],
)
def test_evaluate_single_sentence(
    gold: list[Span],
    pred: list[Span],
    per_class: dict[str, tuple[float, float, float, int]],
    micro: tuple[float, float, float, int],
    macro: tuple[float, float, float, int],
    n_pred: int,
    macro_classes: tuple[str, ...],
) -> None:
    result = _evaluate([_sentence(0, 4, gold)], {0: pred})
    assert result.split == "test"
    assert result.n_sentences == 1
    assert result.n_gold_entities == len(gold)
    assert result.n_pred_entities == n_pred
    assert set(result.per_class) == set(per_class)
    for cls, values in per_class.items():
        _check(result.per_class[cls], *values)
    _check(result.micro, *micro)
    _check(result.macro, *macro)
    assert result.macro_classes == macro_classes


def test_evaluate_mixed() -> None:
    result = _evaluate(MIXED_SENTENCES, MIXED_PREDICTIONS)
    assert list(result.per_class) == ["PER", "ORG", "LOC"]  # ordine ENTITY_CLASSES
    _check(result.per_class["PER"], 1.0, 1.0, 1.0, 2)
    _check(result.per_class["LOC"], 0.0, 0.0, 0.0, 1)
    _check(result.per_class["ORG"], 1.0, 1.0, 1.0, 1)
    _check(result.micro, 0.6, 0.75, 2 / 3, 4)
    _check(result.macro, 2 / 3, 2 / 3, 2 / 3, 4)
    assert (result.n_gold_entities, result.n_pred_entities) == (4, 5)
    assert result.macro_classes == ("LOC", "ORG", "PER")


@pytest.mark.parametrize(
    "pred", [[], [Span(0, 0, "PER")]], ids=["pred vuota", "pred non vuota"]
)
def test_evaluate_empty_ground_truth(pred: list[Span]) -> None:
    with pytest.raises(EmptyGroundTruthError):
        _evaluate([_sentence(0, 4, [])], {0: pred})


@pytest.mark.parametrize(
    ("sentences", "predictions"),
    [
        ([_sentence(0, 4, []), _sentence(1, 4, [])], {0: []}),
        ([_sentence(0, 4, [])], {0: [], 1: []}),
        ([_sentence(0, 4, []), _sentence(0, 4, [])], {0: []}),
        (
            [_sentence(0, 4, [], "test"), _sentence(1, 4, [], "validation")],
            {0: [], 1: []},
        ),
    ],
    ids=["mancante", "in più", "indice duplicato", "split diversi"],
)
def test_evaluate_alignment_error(
    sentences: list[Sentence], predictions: dict[int, list[Span]]
) -> None:
    with pytest.raises(AlignmentError):
        _evaluate(sentences, predictions)


def test_evaluate_invalid_prediction_span_names_sentence() -> None:
    sentences = [_sentence(3, 4, [Span(0, 0, "PER")])]
    with pytest.raises(InvalidSpanError, match=r"test\[3\]"):
        _evaluate(sentences, {3: [Span(0, 9, "PER")]})


def test_evaluate_prediction_order_is_irrelevant() -> None:
    reversed_predictions = dict(reversed(list(MIXED_PREDICTIONS.items())))
    assert list(reversed_predictions) == [1, 0]
    assert _evaluate(MIXED_SENTENCES, reversed_predictions) == _evaluate(
        MIXED_SENTENCES, MIXED_PREDICTIONS
    )


def test_evaluate_uses_same_conversion_for_gold_and_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Sequence[Span]] = []
    original = evaluator.spans_to_tags

    def counting(spans: Sequence[Span], n_tokens: int) -> list[str]:
        calls.append(spans)
        return original(spans, n_tokens)

    monkeypatch.setattr(evaluator, "spans_to_tags", counting)
    _evaluate(MIXED_SENTENCES, MIXED_PREDICTIONS)
    assert len(calls) == 4


def test_evaluate_fixtures_perfect_predictions() -> None:
    for name in SPLITS:
        lines = (FIXTURES / f"{name}.jsonl").read_text("utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        sentences = [
            build_sentence(name, i, row["tokens"], row["ner_tags"])
            for i, row in enumerate(rows)
        ]
        predictions = {s.index: list(s.spans) for s in sentences}
        result = _evaluate(sentences, predictions)
        present = tuple(sorted({sp.label for s in sentences for sp in s.spans}))
        _check(result.micro, 1.0, 1.0, 1.0, result.n_gold_entities)
        _check(result.macro, 1.0, 1.0, 1.0, result.n_gold_entities)
        assert result.macro_classes == present


def test_save_report(tmp_path: Path) -> None:
    result = _evaluate(MIXED_SENTENCES, MIXED_PREDICTIONS)
    extra = {"seed": 42, "note": "è"}
    path = save_report(
        result, model="baseline", extra=extra, reports_dir=tmp_path / "r"
    )
    assert path == tmp_path / "r" / "metrics_baseline_test.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == [
        "model",
        "split",
        "n_sentences",
        "n_gold_entities",
        "n_pred_entities",
        "seqeval_version",
        "mode",
        "scheme",
        "zero_division",
        "macro_classes",
        "micro",
        "macro",
        "per_class",
        "extra",
    ]
    assert data["model"] == "baseline"
    assert data["split"] == "test"
    assert (data["n_sentences"], data["n_gold_entities"]) == (2, 4)
    assert data["n_pred_entities"] == 5
    assert data["seqeval_version"] == version("seqeval")
    assert (data["mode"], data["scheme"], data["zero_division"]) == (
        "strict",
        "IOB2",
        0,
    )
    assert data["macro_classes"] == ["LOC", "ORG", "PER"]
    assert list(data["micro"]) == ["precision", "recall", "f1", "support"]
    assert data["micro"]["precision"] == pytest.approx(0.6)
    assert data["micro"]["recall"] == pytest.approx(0.75)
    assert data["macro"]["f1"] == pytest.approx(2 / 3)
    assert data["per_class"]["PER"]["support"] == 2
    assert list(data["per_class"]) == ["PER", "ORG", "LOC"]
    assert isinstance(data["micro"]["support"], int)
    assert isinstance(data["per_class"]["LOC"]["f1"], float)
    assert data["extra"] == extra
    first = path.read_bytes()
    save_report(result, model="baseline", extra=extra, reports_dir=tmp_path / "r")
    assert path.read_bytes() == first


def _two_reports(tmp_path: Path) -> tuple[Path, Path]:
    baseline = _evaluate(MIXED_SENTENCES, MIXED_PREDICTIONS)
    perfect = _evaluate(MIXED_SENTENCES, {s.index: s.spans for s in MIXED_SENTENCES})
    return (
        save_report(baseline, model="baseline", extra={}, reports_dir=tmp_path),
        save_report(perfect, model="finetuned", extra={}, reports_dir=tmp_path),
    )


def test_write_comparison(tmp_path: Path) -> None:
    base, fine = _two_reports(tmp_path)
    path = write_comparison(base, fine, reports_dir=tmp_path)
    assert path == tmp_path / "comparison_test.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["row"] for r in rows] == ["micro", "macro", *config.ENTITY_CLASSES]
    assert len(rows) == 16
    by_row = {r["row"]: r for r in rows}
    assert all(v == "" for k, v in by_row["ANIM"].items() if k != "row")
    assert by_row["LOC"]["f1_baseline"] == "0.0000"
    assert by_row["LOC"]["f1_finetuned"] == "1.0000"
    assert by_row["LOC"]["delta_f1"] == "1.0000"
    assert by_row["PER"]["delta_f1"] == "0.0000"
    assert by_row["micro"]["precision_baseline"] == "0.6000"
    assert by_row["micro"]["recall_baseline"] == "0.7500"
    assert by_row["micro"]["delta_f1"] == "0.3333"
    assert {
        k: by_row[k]["support"] for k in ("micro", "macro", "PER", "LOC", "ORG")
    } == {
        "micro": "4",
        "macro": "4",
        "PER": "2",
        "LOC": "1",
        "ORG": "1",
    }


def _other_split(data: dict) -> None:
    data["split"] = "validation"


def _other_support(data: dict) -> None:
    data["per_class"]["PER"]["support"] = 3


@pytest.mark.parametrize("mutate", [_other_split, _other_support])
def test_write_comparison_incompatible(
    tmp_path: Path, mutate: Callable[[dict], None]
) -> None:
    base, fine = _two_reports(tmp_path)
    data = json.loads(fine.read_text(encoding="utf-8"))
    mutate(data)
    fine.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(IncompatibleReportsError):
        write_comparison(base, fine, reports_dir=tmp_path)


@pytest.mark.parametrize("model", ["base", "", "Baseline", "x/y", "finetuned "])
def test_save_report_rejects_unknown_model(tmp_path: Path, model: str) -> None:
    result = _evaluate(MIXED_SENTENCES, MIXED_PREDICTIONS)
    with pytest.raises(UnknownModelError):
        save_report(result, model=model, extra={}, reports_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_comparison_rejects_swapped_models(tmp_path: Path) -> None:
    base, fine = _two_reports(tmp_path)
    with pytest.raises(IncompatibleReportsError, match="primo"):
        write_comparison(fine, base, reports_dir=tmp_path)
    with pytest.raises(IncompatibleReportsError, match="secondo"):
        write_comparison(base, base, reports_dir=tmp_path)


def _drop_split(data: dict) -> None:
    del data["split"]


def _drop_micro_f1(data: dict) -> None:
    del data["micro"]["f1"]


def _drop_class_support(data: dict) -> None:
    del data["per_class"]["PER"]["support"]


@pytest.mark.parametrize(
    ("mutate", "key"),
    [
        (_drop_split, "'split'"),
        (_drop_micro_f1, "micro.f1"),
        (_drop_class_support, "per_class.PER.support"),
    ],
)
def test_write_comparison_names_file_and_missing_key(
    tmp_path: Path, mutate: Callable[[dict], None], key: str
) -> None:
    base, fine = _two_reports(tmp_path)
    data = json.loads(fine.read_text(encoding="utf-8"))
    mutate(data)
    fine.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(MalformedReportError) as caught:
        write_comparison(base, fine, reports_dir=tmp_path)
    assert str(fine) in str(caught.value)
    assert key in str(caught.value)


@pytest.mark.parametrize("text", ["{", "[]", "{}"])
def test_write_comparison_rejects_foreign_json(tmp_path: Path, text: str) -> None:
    base, fine = _two_reports(tmp_path)
    base.write_text(text, encoding="utf-8")
    with pytest.raises(MalformedReportError, match="baseline_test.json"):
        write_comparison(base, fine, reports_dir=tmp_path)
