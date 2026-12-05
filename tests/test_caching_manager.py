"""Test di src.caching_manager (le predizioni reali arrivano da conftest)."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import transformers

from src import caching_manager, config, multiprocess_engine
from src.caching_manager import (
    CacheCorruptedError,
    atomic_write_text,
    cache_key,
    cache_key_components,
    predict_cached,
)
from src.data_ingestion import Sentence
from src.model_wrapper import ScoredSpan
from src.multiprocess_engine import ModelSpec

PROMPTS = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
SENTENCES = [
    Sentence("validation", 7, ("Mario", "Rossi"), ()),
    Sentence("validation", 3, ("Roma", "è", "bella"), ()),
    Sentence("validation", 11, ("Ciao",), ()),
]
SHA = "ab" * 32
Predictions = dict[int, list[ScoredSpan]]


class Calls:
    """Stub di ``predict_parallel`` che conta le chiamate."""

    def __init__(self, result: Predictions) -> None:
        self.result = result
        self.n = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Predictions:
        self.n += 1
        return self.result


def _stub(monkeypatch: pytest.MonkeyPatch, result: Predictions) -> Calls:
    calls = Calls(result)
    monkeypatch.setattr(multiprocess_engine, "predict_parallel", calls)
    return calls


def _small() -> Predictions:
    return {
        7: [ScoredSpan(0, 1, "PER", 0.75), ScoredSpan(1, 1, "LOC", 0.2500000298)],
        3: [],
        11: [ScoredSpan(0, 0, "ORG", 0.9894587993621826)],
    }


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / config.TRAINING_METADATA_FILE).write_text(
        json.dumps({"weights_sha256": SHA}), encoding="utf-8"
    )
    return folder


def _components(
    sentences: list[Sentence] | None = None,
    prompts: dict[str, str] | None = None,
    spec: ModelSpec | None = None,
    threshold: float = 0.2,
    batch_size: int = 8,
) -> dict[str, Any]:
    return cache_key_components(
        SENTENCES if sentences is None else sentences,
        PROMPTS if prompts is None else prompts,
        ModelSpec("baseline") if spec is None else spec,
        threshold=threshold,
        batch_size=batch_size,
    )


# --- chiave ---


def test_components_are_plain_json() -> None:
    components = _components()
    assert json.loads(json.dumps(components)) == components
    assert components["model"]["weights_sha256"] is None
    assert components["labels"][0] == ["PER", PROMPTS["PER"]]
    assert components["data"]["sentences"] == [
        ["validation", 7],
        ["validation", 3],
        ["validation", 11],
    ]
    assert "num_workers" not in json.dumps(components)


def test_finetuned_components_read_the_metadata_sha(weights_dir: Path) -> None:
    components = _components(spec=ModelSpec("finetuned", weights_dir))
    assert components["model"]["weights_sha256"] == SHA
    assert components["model"]["kind"] == "finetuned"


def _mutate_path(path: tuple[str, ...], value: Any) -> Any:
    def apply(components: dict[str, Any]) -> None:
        node = components
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = value

    return apply


COMPONENT_CHANGES = {
    "format_version": _mutate_path(("format_version",), 2),
    "kind": _mutate_path(("model", "kind"), "finetuned"),
    "model_id": _mutate_path(("model", "model_id"), "altro/modello"),
    "model_revision": _mutate_path(("model", "model_revision"), "0" * 40),
    "weights_sha256": _mutate_path(("model", "weights_sha256"), SHA),
    "labels_content": _mutate_path(("labels", 0, 1), "individual"),
    "dataset_revision": _mutate_path(("data", "dataset_revision"), "0" * 40),
    "split": _mutate_path(("data", "sentences", 0, 0), "train"),
    "index": _mutate_path(("data", "sentences", 0, 1), 8),
    "flat_ner": _mutate_path(("decoding", "flat_ner"), not config.FLAT_NER),
    "multi_label": _mutate_path(("decoding", "multi_label"), not config.MULTI_LABEL),
    "batch_size": _mutate_path(("decoding", "batch_size"), 4),
    "threshold": _mutate_path(("decoding", "threshold"), 0.25),
    "worker_num_threads": _mutate_path(("decoding", "worker_num_threads"), 2),
    "tokenizer_revision": _mutate_path(("env", "tokenizer_revision"), "0" * 40),
    "transformers": _mutate_path(("env", "transformers"), "0.0.0"),
    "torch": _mutate_path(("env", "torch"), "0.0.0+cu132"),
    "gliner": _mutate_path(("env", "gliner"), "0.0.0"),
    "platform": _mutate_path(("env", "platform"), "linux"),
}


@pytest.mark.parametrize("change", COMPONENT_CHANGES.values(), ids=COMPONENT_CHANGES)
def test_key_changes_with_every_component(change: Any) -> None:
    base = _components()
    changed = copy.deepcopy(base)
    change(changed)
    assert changed != base
    assert cache_key(changed) != cache_key(base)


def test_every_component_is_in_the_components() -> None:
    """Ogni voce di COMPONENT_CHANGES esiste davvero nei componenti."""
    components = _components()
    for change in COMPONENT_CHANGES.values():
        change(copy.deepcopy(components))  # KeyError/IndexError se il percorso manca


def test_key_is_a_sha256_hex() -> None:
    key = cache_key(_components())
    assert len(key) == 64
    assert set(key) <= set("0123456789abcdef")


def _reversed_prompts() -> dict[str, str]:
    return dict(reversed(list(PROMPTS.items())))


@pytest.mark.parametrize(
    ("kwargs", "label"),
    [
        ({"prompts": _reversed_prompts()}, "etichette riordinate"),
        ({"sentences": SENTENCES[::-1]}, "indici riordinati"),
        ({"sentences": SENTENCES[:2]}, "meno frasi"),
        ({"batch_size": 4}, "batch"),
        ({"threshold": 0.25}, "soglia"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_components_follow_the_inputs(kwargs: dict[str, Any], label: str) -> None:
    assert cache_key(_components(**kwargs)) != cache_key(_components())


def test_key_ignores_num_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _stub(monkeypatch, _small())
    for workers in (1, 2, 4):
        predict_cached(
            SENTENCES,
            PROMPTS,
            ModelSpec("baseline"),
            num_workers=workers,
            cache_dir=tmp_path,
        )
    assert calls.n == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize(
    ("target", "attribute", "value"),
    [
        (caching_manager, "tokenizer_revision", lambda: "0" * 40),
        (transformers, "__version__", "0.0.0"),
        (torch, "__version__", "0.0.0+cu132"),
        (caching_manager, "gliner_version", "0.0.0"),
        (caching_manager.sys, "platform", "linux-test"),
    ],
    ids=["tokenizer", "transformers", "torch", "gliner", "platform"],
)
def test_environment_enters_the_key(
    monkeypatch: pytest.MonkeyPatch, target: Any, attribute: str, value: Any
) -> None:
    before = cache_key(_components())
    monkeypatch.setattr(target, attribute, value)
    assert cache_key(_components()) != before


_PROBE = """
import sys
from src.caching_manager import cache_key, cache_key_components
from src.data_ingestion import Sentence
from src.multiprocess_engine import ModelSpec
from src import config
sentences = [Sentence("validation", i, ("a",), ()) for i in (5, 2, 9)]
prompts = config.LABEL_PROMPTS["simple"]["en"]
print(cache_key(cache_key_components(
    sentences, prompts, ModelSpec("baseline"), threshold=0.2, batch_size=8)))
"""


def test_key_is_identical_across_processes() -> None:
    root = Path(__file__).resolve().parents[1]
    outputs = []
    for seed in ("1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "HF_HUB_OFFLINE": "1"}
        run = subprocess.run(
            [sys.executable, "-c", _PROBE],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(run.stdout.strip().splitlines()[-1])
    sentences = [Sentence("validation", i, ("a",), ()) for i in (5, 2, 9)]
    here = cache_key(
        cache_key_components(
            sentences,
            config.LABEL_PROMPTS["simple"]["en"],
            ModelSpec("baseline"),
            threshold=0.2,
            batch_size=8,
        )
    )
    assert outputs == [here, here]


# --- hit / miss ---


def test_miss_then_hit_calls_the_engine_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected = _small()
    calls = _stub(monkeypatch, expected)
    first = predict_cached(
        SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path
    )
    assert calls.n == 1
    assert first == expected

    def forbidden(*args: Any, **kwargs: Any) -> Predictions:
        raise AssertionError("predict_parallel chiamato su un hit")

    monkeypatch.setattr(multiprocess_engine, "predict_parallel", forbidden)
    second = predict_cached(
        SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path
    )
    assert second == expected


def test_cache_dir_is_created(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _stub(monkeypatch, _small())
    target = tmp_path / "a" / "b"
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=target)
    assert len(list(target.glob("*.json"))) == 1


def test_engine_receives_the_parameters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def spy(sentences: Any, prompts: Any, spec: Any, **kwargs: Any) -> Predictions:
        seen.update(kwargs)
        return _small()

    monkeypatch.setattr(multiprocess_engine, "predict_parallel", spy)
    predict_cached(
        SENTENCES,
        PROMPTS,
        ModelSpec("baseline"),
        threshold=0.3,
        batch_size=4,
        num_workers=2,
        cache_dir=tmp_path,
    )
    assert seen == {"threshold": 0.3, "batch_size": 4, "num_workers": 2}


def test_defaults_come_from_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def spy(sentences: Any, prompts: Any, spec: Any, **kwargs: Any) -> Predictions:
        seen.update(kwargs)
        return _small()

    monkeypatch.setattr(multiprocess_engine, "predict_parallel", spy)
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    assert seen == {
        "threshold": config.BASE_THRESHOLD,
        "batch_size": config.PREDICTION_BATCH_SIZE,
        "num_workers": config.NUM_WORKERS,
    }


def test_use_cache_false_never_touches_the_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _stub(monkeypatch, _small())
    for _ in range(2):
        predict_cached(
            SENTENCES,
            PROMPTS,
            ModelSpec("baseline"),
            use_cache=False,
            cache_dir=tmp_path,
        )
    assert calls.n == 2
    assert list(tmp_path.iterdir()) == []


def test_use_cache_false_ignores_a_corrupted_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub(monkeypatch, _small())
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    (path,) = tmp_path.glob("*.json")
    path.write_text("{", encoding="utf-8")
    assert (
        predict_cached(
            SENTENCES,
            PROMPTS,
            ModelSpec("baseline"),
            use_cache=False,
            cache_dir=tmp_path,
        )
        == _small()
    )
    assert path.read_text(encoding="utf-8") == "{"


# --- predizioni reali: bit a bit ---


def test_cache_round_trip_is_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    validation37: list[Sentence],
    baseline_reference: Predictions,
) -> None:
    _stub(monkeypatch, baseline_reference)
    computed = predict_cached(
        validation37, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path
    )
    monkeypatch.setattr(
        multiprocess_engine, "predict_parallel", lambda *a, **k: pytest.fail("hit")
    )
    cached = predict_cached(
        validation37, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path
    )
    assert any(cached.values())
    assert list(cached) == list(baseline_reference) == [s.index for s in validation37]
    assert cached == computed == baseline_reference
    for index, spans in baseline_reference.items():
        assert len(cached[index]) == len(spans)
        for got, want in zip(cached[index], spans, strict=True):
            assert type(got) is ScoredSpan
            assert (type(got.start), type(got.end), type(got.label)) == (int, int, str)
            assert type(got.score) is float
            assert got.score.hex() == want.score.hex()


def test_two_writes_give_identical_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub(monkeypatch, _small())
    contents = []
    for name in ("one", "two"):
        predict_cached(
            SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path / name
        )
        (path,) = (tmp_path / name).glob("*.json")
        contents.append((path.name, path.read_bytes()))
    assert contents[0] == contents[1]


def test_file_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _stub(monkeypatch, _small())
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    (path,) = tmp_path.glob("*.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"format_version", "key", "components", "predictions"}
    assert data["key"] == path.stem == cache_key(data["components"])
    assert [entry[0] for entry in data["predictions"]] == [7, 3, 11]
    assert data["predictions"][0] == [
        7,
        [[0, 1, "PER", 0.75], [1, 1, "LOC", 0.2500000298]],
    ]


# --- file parziali o incoerenti ---


def _write_entry(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> Path:
    _stub(monkeypatch, _small())
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=cache_dir)
    (path,) = cache_dir.glob("*.json")
    return path


def _forbid_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Predictions:
        raise AssertionError("predict_parallel chiamato con un file corrotto")

    monkeypatch.setattr(multiprocess_engine, "predict_parallel", forbidden)


def _assert_corrupted(cache_dir: Path, path: Path, before: bytes) -> None:
    with pytest.raises(CacheCorruptedError, match="cancellare") as info:
        predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=cache_dir)
    assert str(path) in str(info.value)
    assert path.read_bytes() == before


def test_truncated_file_raises_and_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _write_entry(monkeypatch, tmp_path)
    full = path.read_bytes()
    path.write_bytes(full[: len(full) // 2])
    before = path.read_bytes()
    _forbid_engine(monkeypatch)
    with pytest.raises(CacheCorruptedError) as info:
        predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    assert isinstance(info.value.__cause__, json.JSONDecodeError)
    assert str(path) in str(info.value)
    assert path.read_bytes() == before


def test_invalid_utf8_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = _write_entry(monkeypatch, tmp_path)
    path.write_bytes(b"\xff\xfe\x00")
    before = path.read_bytes()
    _forbid_engine(monkeypatch)
    _assert_corrupted(tmp_path, path, before)


def test_os_error_on_read_propagates_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _write_entry(monkeypatch, tmp_path)
    before = path.read_bytes()
    _forbid_engine(monkeypatch)
    real_read_text = Path.read_text

    def locked(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == path:
            raise PermissionError(13, "Accesso negato")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(PermissionError) as info:
        predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    assert not isinstance(info.value, CacheCorruptedError)
    assert path.read_bytes() == before


def _edit(path: Path, change: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _drop(field: str) -> Any:
    return lambda data: data.pop(field)


def _set(field: str, value: Any) -> Any:
    return lambda data: data.__setitem__(field, value)


def _span(change: Any) -> Any:
    return lambda data: change(data["predictions"][0][1][0])


CORRUPTIONS = {
    "root_is_a_list": lambda data: data.clear() or data.update(),
    "missing_key": _drop("key"),
    "missing_components": _drop("components"),
    "missing_predictions": _drop("predictions"),
    "missing_format_version": _drop("format_version"),
    "other_key": _set("key", "0" * 64),
    "other_format_version": _set("format_version", 2),
    "bool_format_version": _set("format_version", True),
    "components_not_object": _set("components", []),
    "predictions_not_list": _set("predictions", {}),
    "entry_malformed": _set("predictions", [[7]]),
    "index_is_string": lambda d: d["predictions"][0].__setitem__(0, "7"),
    "index_is_bool": lambda d: d["predictions"][0].__setitem__(0, True),
    "swapped_order": lambda d: d["predictions"].reverse(),
    "missing_sentence": lambda d: d["predictions"].pop(),
    "extra_sentence": lambda d: d["predictions"].append([99, []]),
    "other_index": lambda d: d["predictions"][0].__setitem__(0, 8),
    "spans_not_list": lambda d: d["predictions"][0].__setitem__(1, "x"),
    "span_short": _span(lambda s: s.pop()),
    "start_is_float": _span(lambda s: s.__setitem__(0, 0.0)),
    "label_is_int": _span(lambda s: s.__setitem__(2, 3)),
    "score_is_int": _span(lambda s: s.__setitem__(3, 1)),
    "score_is_string": _span(lambda s: s.__setitem__(3, "0.5")),
}


@pytest.mark.parametrize("change", CORRUPTIONS.values(), ids=CORRUPTIONS)
def test_incoherent_file_raises_and_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: Any
) -> None:
    path = _write_entry(monkeypatch, tmp_path)
    if change is CORRUPTIONS["root_is_a_list"]:
        path.write_text("[]", encoding="utf-8")
    else:
        _edit(path, change)
    before = path.read_bytes()
    _forbid_engine(monkeypatch)
    _assert_corrupted(tmp_path, path, before)


def test_non_finite_score_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _write_entry(monkeypatch, tmp_path)
    text = path.read_text(encoding="utf-8").replace("0.75", "NaN")
    path.write_text(text, encoding="utf-8")
    before = path.read_bytes()
    _forbid_engine(monkeypatch)
    _assert_corrupted(tmp_path, path, before)


def test_unwritable_result_leaves_no_file_and_next_call_is_a_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _stub(monkeypatch, _small())
    real_replace = os.replace

    def failing(src: Any, dst: Any) -> None:
        raise OSError("disco pieno")

    monkeypatch.setattr(caching_manager.os, "replace", failing)
    with pytest.raises(OSError, match="disco pieno"):
        predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(caching_manager.os, "replace", real_replace)
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    assert calls.n == 2
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_orphan_tmp_is_not_a_hit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _write_entry(monkeypatch, tmp_path)
    good = path.read_bytes()
    path.unlink()
    orphan = path.with_name(path.name + ".tmp")
    orphan.write_bytes(good)
    calls = _stub(monkeypatch, _small())
    predict_cached(SENTENCES, PROMPTS, ModelSpec("baseline"), cache_dir=tmp_path)
    assert calls.n == 1
    assert path.read_bytes() == good
    assert not orphan.exists()


# --- atomic_write_text ---


def test_atomic_write_creates_and_replaces(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    atomic_write_text(path, "uno\n")
    atomic_write_text(path, "due\n")
    assert path.read_bytes() == b"due\n"
    assert [p.name for p in tmp_path.iterdir()] == ["f.txt"]


def test_atomic_write_uses_lf_and_utf8(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    atomic_write_text(path, "è\nx\n")
    assert path.read_bytes() == "è\nx\n".encode()


def test_atomic_write_failure_keeps_the_old_file_and_removes_the_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "f.txt"
    atomic_write_text(path, "vecchio")

    def failing(src: Any, dst: Any) -> None:
        raise OSError("boom")

    monkeypatch.setattr(caching_manager.os, "replace", failing)
    with pytest.raises(OSError, match="boom"):
        atomic_write_text(path, "nuovo")
    assert path.read_text(encoding="utf-8") == "vecchio"
    assert [p.name for p in tmp_path.iterdir()] == ["f.txt"]


def test_atomic_write_goes_through_a_tmp_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "f.txt"
    seen: dict[str, bytes] = {}
    real_replace = os.replace

    def spy(src: Any, dst: Any) -> None:
        seen["src"] = Path(src).read_bytes()
        assert not Path(dst).exists()
        real_replace(src, dst)

    monkeypatch.setattr(caching_manager.os, "replace", spy)
    atomic_write_text(path, "x")
    assert seen["src"] == b"x"


def test_trainer_uses_the_shared_atomic_write() -> None:
    from src import trainer

    assert trainer.atomic_write_text is atomic_write_text
