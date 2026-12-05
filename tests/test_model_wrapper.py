"""Test di src.model_wrapper (checkpoint reale in cache, nessuna rete)."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import SharedModel
from gliner import GLiNER
from huggingface_hub import constants

from src import config, model_wrapper
from src.data_ingestion import Sentence, Span, build_sentence
from src.evaluator import AlignmentError, evaluate
from src.model_wrapper import (
    LabelPromptError,
    ScoredSpan,
    SearchRow,
    TokenizerRevisionError,
    ensure_model_files,
    filter_by_threshold,
    predict_scored,
    search_combination,
    select_best,
    tokenizer_revision,
    validate_label_prompts,
    write_threshold_search,
)

FIXTURE = Path(__file__).parent / "fixtures" / "multinerd_mini" / "validation.jsonl"
PROMPTS = config.LABEL_PROMPTS["simple"]["en"]
HAND_WRITTEN = [
    "Giuseppe Garibaldi nacque a Nizza nel 1807 .",
    "La Ferrari ha presentato a Maranello una nuova automobile .",
    "Il cane del pastore abbaiava davanti alla chiesa di Assisi .",
    "Marco Polo partì da Venezia verso la Cina .",
    "Il Milan ha vinto la partita contro la Juventus a San Siro .",
    "Dante Alighieri scrisse la Divina Commedia nel Trecento .",
]


@pytest.fixture(scope="module")
def model(shared_model: SharedModel) -> GLiNER:
    return shared_model.get()


@pytest.fixture(scope="module")
def validation() -> list[Sentence]:
    rows = [json.loads(x) for x in FIXTURE.read_text(encoding="utf-8").splitlines()]
    return [
        build_sentence("validation", i, r["tokens"], r["ner_tags"])
        for i, r in enumerate(rows)
    ]


@pytest.fixture(scope="module")
def hand_written() -> list[Sentence]:
    return [
        Sentence("validation", i, tuple(text.split()), ())
        for i, text in enumerate(HAND_WRITTEN)
    ]


def _count(model: GLiNER, trainable_only: bool = True) -> int:
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )


def test_load_model_freezes_only_the_encoder(model: GLiNER) -> None:
    encoder = model.model.token_rep_layer.bert_layer
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0
    assert _count(model) == 11_418_112
    assert _count(model, trainable_only=False) == 288_949_504
    assert not model.training


def test_internal_path_matches_predict_entities(
    model: GLiNER, hand_written: list[Sentence]
) -> None:
    splitter = model.data_processor.words_splitter
    prompt_to_code = {prompt: code for code, prompt in PROMPTS.items()}
    n_spans = 0
    for sentence in hand_written:
        text = " ".join(sentence.tokens)
        words = list(splitter(text))
        # Precondizione: lo splitter di gliner ritrova esattamente i token.
        assert tuple(w[0] for w in words) == sentence.tokens
        start_of = {w[1]: i for i, w in enumerate(words)}
        end_of = {w[2]: i for i, w in enumerate(words)}
        public = model.predict_entities(
            text,
            list(PROMPTS.values()),
            flat_ner=config.FLAT_NER,
            threshold=0.3,
            batch_size=config.PREDICTION_BATCH_SIZE,
        )
        expected = {
            (start_of[e["start"]], end_of[e["end"]], prompt_to_code[e["label"]]): (
                e["score"]
            )
            for e in public
        }
        internal = predict_scored(
            model,
            [sentence],
            PROMPTS,
            threshold=0.3,
            batch_size=config.PREDICTION_BATCH_SIZE,
            flat_ner=config.FLAT_NER,
        )[sentence.index]
        got = {(s.start, s.end, s.label): s.score for s in internal}
        assert got.keys() == expected.keys()
        assert len(internal) == len(public)
        for key, score in got.items():
            assert score == pytest.approx(expected[key], abs=1e-5)
        n_spans += len(got)
    assert n_spans >= 5  # il confronto non è vuoto


@pytest.mark.parametrize("flat_ner", [True, False])
def test_threshold_filter_equals_direct_prediction(
    model: GLiNER, validation: list[Sentence], flat_ner: bool
) -> None:
    low = predict_scored(
        model, validation, PROMPTS, threshold=0.20, batch_size=4, flat_ner=flat_ner
    )
    sizes = set()
    for t in (0.3, 0.5, 0.7):
        direct = predict_scored(
            model, validation, PROMPTS, threshold=t, batch_size=4, flat_ner=flat_ner
        )
        assert filter_by_threshold(low, t) == filter_by_threshold(direct, t)
        sizes.add(sum(len(v) for v in direct.values()))
    # La soglia taglia davvero: il test non passa per caso con output vuoti.
    assert sum(len(v) for v in low.values()) > 0
    assert len(sizes) > 1


@pytest.mark.parametrize(
    ("score", "threshold", "kept"),
    [
        (0.5, 0.5, False),
        (0.5000001, 0.5, True),
        (0.4999999, 0.5, False),
        (0.2, 0.2, False),
        (0.8, 0.75, True),
    ],
)
def test_filter_by_threshold_is_strict(
    score: float, threshold: float, kept: bool
) -> None:
    scored = {7: [ScoredSpan(1, 2, "PER", score)], 9: []}
    result = filter_by_threshold(scored, threshold)
    assert result == {7: [Span(1, 2, "PER")] if kept else [], 9: []}


def _float32_neighbours(t: float) -> list[float]:
    """Score float32 immediatamente sotto, uguali e immediatamente sopra ``t``."""
    base = np.float32(t)
    return [
        float(np.nextafter(base, np.float32(-1))),
        float(base),
        float(np.nextafter(base, np.float32(2))),
    ]


def test_filter_excludes_score_equal_to_float32_threshold() -> None:
    equal = float(np.float32(0.55))
    assert equal > 0.55  # in double sarebbe incluso: è il caso che gliner esclude
    scored = {0: [ScoredSpan(0, 0, "PER", equal)]}
    assert filter_by_threshold(scored, 0.55) == {0: []}
    above = float(np.nextafter(np.float32(0.55), np.float32(2)))
    assert filter_by_threshold({0: [ScoredSpan(0, 0, "PER", above)]}, 0.55) == {
        0: [Span(0, 0, "PER")]
    }


@pytest.mark.parametrize("threshold", config.THRESHOLD_GRID)
def test_filter_matches_torch_float32_comparison(threshold: float) -> None:
    scores = _float32_neighbours(threshold)
    kept = (torch.tensor(scores, dtype=torch.float32) > threshold).tolist()
    scored = {0: [ScoredSpan(i, i, "PER", sc) for i, sc in enumerate(scores)]}
    got = [s.start for s in filter_by_threshold(scored, threshold)[0]]
    assert got == [i for i, keep in enumerate(kept) if keep]
    assert got == [2]  # solo lo score sopra la soglia float32


@pytest.mark.parametrize(
    ("style", "language"),
    [(s, ln) for s in config.LABEL_STYLES for ln in config.LABEL_LANGUAGES],
)
def test_config_prompts_are_valid(style: str, language: str) -> None:
    validate_label_prompts(config.LABEL_PROMPTS[style][language])


def _without(code: str) -> dict[str, str]:
    return {c: p for c, p in PROMPTS.items() if c != code}


@pytest.mark.parametrize(
    "prompts",
    [
        _without("PER"),
        {**PROMPTS, "BIO": "biological entity"},
        {**PROMPTS, "ORG": PROMPTS["PER"]},
        {**PROMPTS, "ORG": ""},
        {**PROMPTS, "ORG": "   "},
    ],
    ids=["missing-key", "extra-key", "duplicate-prompt", "empty", "blank"],
)
def test_invalid_prompts_raise(prompts: dict[str, str]) -> None:
    with pytest.raises(LabelPromptError):
        validate_label_prompts(prompts)


def test_predict_scored_validates_prompts(
    model: GLiNER, validation: list[Sentence]
) -> None:
    with pytest.raises(LabelPromptError):
        predict_scored(model, validation, _without("PER"), threshold=0.5)


def test_predict_scored_calls_eval(model: GLiNER, validation: list[Sentence]) -> None:
    expected = predict_scored(model, validation, PROMPTS, threshold=0.2)
    assert any(expected.values())
    model.train()
    try:
        after_train = predict_scored(model, validation, PROMPTS, threshold=0.2)
        assert not model.training
    finally:
        model.eval()
    assert after_train == expected


def test_output_keys_labels_and_evaluate(
    model: GLiNER, validation: list[Sentence]
) -> None:
    scored = predict_scored(model, validation, PROMPTS, threshold=0.3)
    assert list(scored) == [s.index for s in validation]
    labels = {s.label for spans in scored.values() for s in spans}
    assert labels
    assert labels <= set(config.ENTITY_CLASSES)
    for sentence in validation:
        for s in scored[sentence.index]:
            assert 0 <= s.start <= s.end < len(sentence.tokens)
    result = evaluate(validation, filter_by_threshold(scored, 0.3))
    assert result.n_sentences == len(validation)


def test_duplicate_indices_raise(model: GLiNER, validation: list[Sentence]) -> None:
    with pytest.raises(AlignmentError):
        predict_scored(model, [validation[0], validation[0]], PROMPTS, threshold=0.5)


def test_invalid_batch_size_raises(model: GLiNER, validation: list[Sentence]) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        predict_scored(model, validation, PROMPTS, threshold=0.5, batch_size=0)


def _row(style: str, language: str, t: float, f1: float, n: int = 10) -> SearchRow:
    return SearchRow(style, language, t, 0.5, 0.5, f1, n)


SELECTION_CASES = [
    # (righe, (stile, lingua, soglia) attesi)
    (
        [
            _row("simple", "en", 0.5, 0.60),
            _row("specified", "it", 0.3, 0.7000001),
            _row("simple", "it", 0.5, 0.7),
        ],
        ("specified", "it", 0.3),
    ),
    (
        [_row("simple", "en", 0.3, 0.7), _row("simple", "en", 0.55, 0.7)],
        ("simple", "en", 0.55),
    ),
    (
        [_row("simple", "en", 0.45, 0.7), _row("simple", "en", 0.55, 0.7)],
        ("simple", "en", 0.55),
    ),
    (
        [_row("simple", "en", 0.55, 0.7), _row("simple", "en", 0.5, 0.7)],
        ("simple", "en", 0.5),
    ),
    (
        [_row("specified", "en", 0.5, 0.7), _row("simple", "it", 0.5, 0.7)],
        ("simple", "it", 0.5),
    ),
    (
        [_row("simple", "it", 0.5, 0.7), _row("simple", "en", 0.5, 0.7)],
        ("simple", "en", 0.5),
    ),
]


@pytest.mark.parametrize(("rows", "expected"), SELECTION_CASES)
@pytest.mark.parametrize("reverse", [False, True])
def test_select_best(
    rows: list[SearchRow], expected: tuple[str, str, float], reverse: bool
) -> None:
    ordered = list(reversed(rows)) if reverse else rows
    best = select_best(ordered)
    assert (best.style, best.language, best.threshold) == expected


def test_threshold_grid_literals() -> None:
    grid = config.THRESHOLD_GRID
    assert len(grid) == 13
    assert grid == tuple(sorted(grid))
    assert (grid[0], grid[6], grid[-1]) == (0.2, 0.5, 0.8)
    assert all(round(t * 20) / 20 == t for t in grid)


def test_search_combination_matches_manual_evaluation(
    model: GLiNER, validation: list[Sentence]
) -> None:
    thresholds = (0.2, 0.5, 0.7)
    rows, results, seconds = search_combination(
        model, validation, "simple", "en", thresholds=thresholds, batch_size=4
    )
    assert seconds > 0
    assert [r.threshold for r in rows] == list(thresholds)
    assert set(results) == set(thresholds)
    low = predict_scored(model, validation, PROMPTS, threshold=0.2, batch_size=4)
    for row in rows:
        manual = evaluate(validation, filter_by_threshold(low, row.threshold))
        assert (row.style, row.language) == ("simple", "en")
        assert row.f1 == manual.micro.f1
        assert row.precision == manual.micro.precision
        assert row.recall == manual.micro.recall
        assert row.n_pred_entities == manual.n_pred_entities
        assert results[row.threshold] == manual
    counts = [r.n_pred_entities for r in rows]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > counts[-1]


def test_write_threshold_search(tmp_path: Path) -> None:
    rows: Sequence[SearchRow] = [
        SearchRow("simple", "en", 0.2, 0.123456, 0.5, 2 / 3, 12),
        SearchRow("specified", "it", 0.8, 1.0, 0.0, 0.0, 0),
    ]
    path = write_threshold_search(rows, "validation", tmp_path)
    assert path == tmp_path / "threshold_search_baseline_validation.csv"
    expected = (
        "style,language,threshold,precision,recall,f1,n_pred_entities\n"
        "simple,en,0.20,0.1235,0.5000,0.6667,12\n"
        "specified,it,0.80,1.0000,0.0000,0.0000,0\n"
    )
    assert path.read_bytes() == expected.encode()
    first = path.read_bytes()
    write_threshold_search(rows, "validation", tmp_path)
    assert path.read_bytes() == first


def test_tokenizer_revision_matches_cache_ref() -> None:
    ref = (
        Path(constants.HF_HUB_CACHE)
        / "models--microsoft--mdeberta-v3-base"
        / "refs"
        / "main"
    )
    revision = tokenizer_revision()
    assert revision == ref.read_text(encoding="utf-8").strip()
    assert len(revision) == 40


def test_tokenizer_revision_unknown_repo_raises() -> None:
    with pytest.raises(TokenizerRevisionError):
        tokenizer_revision("nessun-utente/nessun-repo")


def test_write_threshold_search_names_the_file_after_the_model(
    tmp_path: Path,
) -> None:
    rows = [SearchRow("simple", "en", 0.2, 0.5, 0.25, 1 / 3, 7)]
    path = write_threshold_search(
        rows, "validation", tmp_path, model=config.FINETUNED_NAME
    )
    assert path.name == "threshold_search_finetuned_validation.csv"
    assert path.read_text(encoding="utf-8").splitlines()[1] == (
        "simple,en,0.20,0.5000,0.2500,0.3333,7"
    )


def test_ensure_model_files_requests_the_config_repos_and_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def record(name: str) -> Callable[..., None]:
        def fake(*args: object, **kwargs: object) -> None:
            calls.append((name, args, kwargs))

        return fake

    def no_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("il modello non va caricato")

    monkeypatch.setattr(model_wrapper, "snapshot_download", record("snapshot"))
    monkeypatch.setattr(
        model_wrapper.AutoTokenizer, "from_pretrained", record("tokenizer")
    )
    monkeypatch.setattr(model_wrapper.AutoConfig, "from_pretrained", record("config"))
    monkeypatch.setattr(model_wrapper.GLiNER, "from_pretrained", no_model)
    ensure_model_files()
    assert calls == [
        (
            "snapshot",
            (),
            {"repo_id": config.MODEL_ID, "revision": config.MODEL_REVISION},
        ),
        ("tokenizer", (config.ENCODER_NAME,), {}),
        ("config", (config.ENCODER_NAME,), {}),
    ]
