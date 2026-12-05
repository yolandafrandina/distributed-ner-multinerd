"""Test di src.trainer (checkpoint reale in cache, nessuna rete, nessun test split)."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import torch
from gliner import GLiNER
from safetensors.torch import load_file, save_file

from src import config
from src.data_ingestion import Sentence, build_sentence
from src.model_wrapper import ScoredSpan, load_model, predict_scored
from src.trainer import (
    DownloadIntegrityError,
    ReleaseNotConfiguredError,
    TrainOutcome,
    WeightsIntegrityError,
    WeightsKeysError,
    build_training_args,
    download_release_weights,
    download_weights,
    fine_tune,
    hyperparameters,
    load_finetuned,
    read_training_metadata,
    save_trainable,
    sha256_file,
    trainable_state,
)

FIXTURES = Path(__file__).parent / "fixtures" / "multinerd_mini"
PROMPTS = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
N_TRAIN = 16  # 2 passi con batch 8
N_VALIDATION = 8
ENCODER_PREFIX = "token_rep_layer.bert_layer."
TRAINED_PREFIXES = (
    "token_rep_layer.projection.",
    "rnn.",
    "span_rep_layer.",
    "prompt_rep_layer.",
)


def _sentences(split: str, n: int) -> list[Sentence]:
    lines = (FIXTURES / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines[:n]]
    return [
        build_sentence(split, i, r["tokens"], r["ner_tags"]) for i, r in enumerate(rows)
    ]


@pytest.fixture(scope="module")
def train() -> list[Sentence]:
    return _sentences("train", N_TRAIN)


@pytest.fixture(scope="module")
def validation() -> list[Sentence]:
    return _sentences("validation", N_VALIDATION)


@pytest.fixture(scope="module")
def base_model() -> GLiNER:
    return load_model(local_files_only=True)


@pytest.fixture(scope="module")
def base_state(base_model: GLiNER) -> dict[str, torch.Tensor]:
    """Tutti i parametri del checkpoint base, prima di qualunque training."""
    return {n: p.detach().clone() for n, p in base_model.model.named_parameters()}


@pytest.fixture(scope="module")
def outcome(
    train: list[Sentence],
    validation: list[Sentence],
    tmp_path_factory: pytest.TempPathFactory,
) -> TrainOutcome:
    return fine_tune(
        train,
        validation,
        1,
        tmp_path_factory.mktemp("w"),
        local_files_only=True,
    )


@pytest.fixture(scope="module")
def saved(outcome: TrainOutcome, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("s")
    save_trainable(
        outcome.model,
        out,
        profile="test",
        n_train=N_TRAIN,
        n_validation=N_VALIDATION,
        epochs=1,
        eval_history=outcome.eval_history,
        train_runtime=outcome.train_runtime,
    )
    return out


def test_modules_changed_or_frozen(
    outcome: TrainOutcome, base_state: dict[str, torch.Tensor]
) -> None:
    after = dict(outcome.model.model.named_parameters())
    assert after.keys() == base_state.keys()
    encoder = [n for n in after if n.startswith(ENCODER_PREFIX)]
    trained = [n for n in after if n.startswith(TRAINED_PREFIXES)]
    # Nessun tensore non classificato, nessun tensore in due gruppi.
    assert sorted(encoder + trained) == sorted(after)
    assert (len(encoder), len(trained)) == (198, 26)
    for name in encoder:
        assert torch.equal(after[name].detach(), base_state[name]), name
    for prefix in TRAINED_PREFIXES:
        names = [n for n in trained if n.startswith(prefix)]
        assert names, prefix
        for name in names:
            assert not torch.equal(after[name].detach(), base_state[name]), name


_PROBE = """
import json, sys
from pathlib import Path
import torch
from src.data_ingestion import build_sentence
from src.trainer import fine_tune, trainable_state
fixtures = Path(sys.argv[2])
def load(split, n):
    lines = (fixtures / (split + ".jsonl")).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines[:n]]
    return [build_sentence(split, i, r["tokens"], r["ner_tags"])
            for i, r in enumerate(rows)]
import tempfile
with tempfile.TemporaryDirectory() as work:
    out = fine_tune(load("train", 16), load("validation", 8), 1, Path(work),
                    local_files_only=True)
torch.save(trainable_state(out.model), sys.argv[1])
"""


def test_two_processes_give_identical_trainable_weights(tmp_path: Path) -> None:
    states = []
    for run in range(2):
        out = tmp_path / f"state{run}.pt"
        env = {"PYTHONHASHSEED": "0", "HF_HUB_OFFLINE": "1"}
        subprocess.run(
            [sys.executable, "-c", _PROBE, str(out), str(FIXTURES)],
            check=True,
            cwd=config.PROJECT_ROOT,
            env={**os.environ, **env},
            capture_output=True,
        )
        states.append(torch.load(out))
    assert len(states[0]) == 26
    assert states[0].keys() == states[1].keys()
    for name in states[0]:
        assert torch.equal(states[0][name], states[1][name]), name


def test_save_and_load_give_identical_predictions(
    outcome: TrainOutcome, saved: Path, validation: list[Sentence]
) -> None:
    kwargs = {"threshold": 0.20, "batch_size": config.PREDICTION_BATCH_SIZE}
    expected = predict_scored(outcome.model, validation, PROMPTS, **kwargs)
    loaded = load_finetuned(saved, local_files_only=True)
    got = predict_scored(loaded, validation, PROMPTS, **kwargs)
    assert got == expected  # score compresi, confronto esatto
    assert sum(len(v) for v in expected.values()) > 0
    assert all(isinstance(s, ScoredSpan) for v in got.values() for s in v)


def test_load_finetuned_restores_every_trained_tensor(
    outcome: TrainOutcome, saved: Path
) -> None:
    loaded = trainable_state(load_finetuned(saved, local_files_only=True))
    expected = trainable_state(outcome.model)
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[n], expected[n]) for n in expected)


def test_saved_metadata(outcome: TrainOutcome, saved: Path) -> None:
    meta = read_training_metadata(saved)
    weights = saved / config.TRAINABLE_WEIGHTS_FILE
    assert meta["weights_sha256"] == sha256_file(weights)
    assert meta["n_tensors"] == len(meta["tensor_names"]) == 26
    assert meta["n_parameters"] == 11_418_112
    assert meta["model_revision"] == config.MODEL_REVISION
    assert meta["hyperparameters"] == hyperparameters()
    assert meta["eval_loss"] == outcome.eval_history
    assert not list(saved.glob("*.tmp"))


def _copy_with(saved: Path, dest: Path, state: dict[str, torch.Tensor]) -> Path:
    """Copia ``saved`` in ``dest`` con pesi ``state`` e SHA aggiornato."""
    shutil.copytree(saved, dest)
    weights = dest / config.TRAINABLE_WEIGHTS_FILE
    save_file(state, str(weights))
    meta = read_training_metadata(dest)
    meta["weights_sha256"] = sha256_file(weights)
    (dest / config.TRAINING_METADATA_FILE).write_text(json.dumps(meta))
    return dest


def test_load_rejects_altered_weights(saved: Path, tmp_path: Path) -> None:
    dest = tmp_path / "altered"
    shutil.copytree(saved, dest)
    weights = dest / config.TRAINABLE_WEIGHTS_FILE
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0xFF
    weights.write_bytes(bytes(data))
    with pytest.raises(WeightsIntegrityError):
        load_finetuned(dest, local_files_only=True)


def test_load_rejects_unexpected_key(saved: Path, tmp_path: Path) -> None:
    state = load_file(str(saved / config.TRAINABLE_WEIGHTS_FILE))
    state["extra.weight"] = torch.zeros(2)
    dest = _copy_with(saved, tmp_path / "extra", state)
    with pytest.raises(WeightsKeysError, match="extra.weight"):
        load_finetuned(dest, local_files_only=True)


def test_load_rejects_extra_missing_key(saved: Path, tmp_path: Path) -> None:
    state = load_file(str(saved / config.TRAINABLE_WEIGHTS_FILE))
    del state["rnn.lstm.bias_ih_l0"]
    dest = _copy_with(saved, tmp_path / "missing", state)
    with pytest.raises(WeightsKeysError, match="rnn.lstm.bias_ih_l0"):
        load_finetuned(dest, local_files_only=True)


def test_training_args_use_config_values(base_model: GLiNER, tmp_path: Path) -> None:
    args = build_training_args(base_model, tmp_path, 3)
    for name, value in hyperparameters().items():
        if name != "report_to":  # transformers normalizza "none" in []
            assert getattr(args, name) == value, name
    # Valori che il default di gliner/transformers cambierebbe.
    assert args.max_steps == -1  # il default di gliner è 10000
    assert args.num_train_epochs == 3
    assert args.dataloader_num_workers == 0  # default di gliner: 1
    assert args.save_strategy == "no"
    assert args.masking == "none"  # default di TrainingArguments: "global"
    assert args.warmup_steps == 0
    assert args.warmup_ratio == 0.1
    assert args.get_warmup_steps(30) == 3
    assert args.get_warmup_steps(1500) == 150
    assert args.eval_strategy == "epoch"
    assert args.logging_strategy == "epoch"
    assert args.report_to == []
    assert not args.fp16
    assert not args.bf16
    assert args.use_cpu == (not torch.cuda.is_available())


@pytest.mark.parametrize(
    ("constant", "value", "field"),
    [
        ("LEARNING_RATE", 1e-3, "learning_rate"),
        ("OTHERS_LEARNING_RATE", 2e-3, "others_lr"),
        ("WEIGHT_DECAY", 0.3, "weight_decay"),
        ("WARMUP_RATIO", 0.25, "warmup_ratio"),
        ("MAX_GRAD_NORM", 0.5, "max_grad_norm"),
        ("TRAIN_BATCH_SIZE", 4, "per_device_train_batch_size"),
        ("MAX_STEPS", 7, "max_steps"),
        ("MASKING", "global", "masking"),
        ("DATALOADER_NUM_WORKERS", 2, "dataloader_num_workers"),
        ("LR_SCHEDULER_TYPE", "cosine", "lr_scheduler_type"),
    ],
)
def test_training_args_follow_config(
    monkeypatch: pytest.MonkeyPatch,
    base_model: GLiNER,
    tmp_path: Path,
    constant: str,
    value: object,
    field: str,
) -> None:
    monkeypatch.setattr(config, constant, value)
    args = build_training_args(base_model, tmp_path, 1)
    assert getattr(args, field) == value


def test_validation_loss_history(
    train: list[Sentence], validation: list[Sentence], tmp_path: Path
) -> None:
    # Training proprio: costruire altri TrainingArguments (test precedenti)
    # azzera lo stato globale di accelerate e il Trainer di un fixture condiviso
    # non potrebbe più valutare.
    outcome = fine_tune(train, validation, 1, tmp_path, local_files_only=True)
    assert [e["epoch"] for e in outcome.eval_history] == [0.0, 1.0]
    assert all(math.isfinite(e["eval_loss"]) for e in outcome.eval_history)
    # 16 frasi, batch 8, 1 epoca: 2 passi (max_steps -1 non tronca le epoche).
    assert outcome.trainer.state.global_step == 2
    assert outcome.train_runtime > 0
    trainer = outcome.trainer
    first = trainer.evaluate()["eval_loss"]
    second = trainer.evaluate()["eval_loss"]
    assert first == second
    assert first == pytest.approx(outcome.eval_history[1]["eval_loss"], rel=1e-5)


def test_download_weights_from_file_url(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"pesi di prova")
    dest = tmp_path / "out" / "weights.bin"
    result = download_weights(source.as_uri(), dest, sha256_file(source))
    assert result == dest
    assert dest.read_bytes() == b"pesi di prova"
    assert [p.name for p in dest.parent.iterdir()] == ["weights.bin"]


def test_download_weights_wrong_sha_leaves_nothing(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"pesi di prova")
    dest = tmp_path / "out" / "weights.bin"
    with pytest.raises(DownloadIntegrityError):
        download_weights(source.as_uri(), dest, "0" * 64)
    assert list(dest.parent.iterdir()) == []


def test_download_release_weights_requires_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config, "WEIGHTS_URL", None)
    monkeypatch.setattr(config, "WEIGHTS_SHA256", None)
    with pytest.raises(ReleaseNotConfiguredError):
        download_release_weights(tmp_path)


def _configure_release(
    monkeypatch: pytest.MonkeyPatch, saved: Path, *, metadata_sha: str | None = None
) -> None:
    weights = saved / config.TRAINABLE_WEIGHTS_FILE
    meta = saved / config.TRAINING_METADATA_FILE
    monkeypatch.setattr(config, "WEIGHTS_URL", weights.as_uri())
    monkeypatch.setattr(config, "WEIGHTS_SHA256", sha256_file(weights))
    monkeypatch.setattr(config, "METADATA_URL", meta.as_uri())
    monkeypatch.setattr(config, "METADATA_SHA256", metadata_sha or sha256_file(meta))


def test_download_release_weights_gives_a_loadable_folder(
    monkeypatch: pytest.MonkeyPatch,
    outcome: TrainOutcome,
    saved: Path,
    validation: list[Sentence],
    tmp_path: Path,
) -> None:
    _configure_release(monkeypatch, saved)
    dest = tmp_path / "dest"
    path = download_release_weights(dest)
    assert path == dest / config.TRAINABLE_WEIGHTS_FILE
    assert sorted(p.name for p in dest.iterdir()) == sorted(
        [config.TRAINABLE_WEIGHTS_FILE, config.TRAINING_METADATA_FILE]
    )
    for name in (config.TRAINABLE_WEIGHTS_FILE, config.TRAINING_METADATA_FILE):
        assert (dest / name).read_bytes() == (saved / name).read_bytes()
    kwargs = {"threshold": 0.20, "batch_size": config.PREDICTION_BATCH_SIZE}
    expected = predict_scored(outcome.model, validation, PROMPTS, **kwargs)
    loaded = load_finetuned(dest, local_files_only=True)
    assert predict_scored(loaded, validation, PROMPTS, **kwargs) == expected


def test_download_release_weights_wrong_metadata_sha_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch, saved: Path, tmp_path: Path
) -> None:
    _configure_release(monkeypatch, saved, metadata_sha="0" * 64)
    dest = tmp_path / "dest"
    with pytest.raises(DownloadIntegrityError):
        download_release_weights(dest)
    assert list(dest.iterdir()) == []


@pytest.mark.parametrize("missing", ["WEIGHTS_URL", "METADATA_SHA256"])
def test_download_release_weights_requires_every_constant(
    monkeypatch: pytest.MonkeyPatch, saved: Path, tmp_path: Path, missing: str
) -> None:
    _configure_release(monkeypatch, saved)
    monkeypatch.setattr(config, missing, None)
    with pytest.raises(ReleaseNotConfiguredError):
        download_release_weights(tmp_path)


PYPI_REGISTRY = "https://pypi.org/simple"
NOTEBOOK = config.PROJECT_ROOT / "notebooks" / "colab_training.ipynb"


def test_notebook_is_clean_and_has_the_commands() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    sources = "\n".join("".join(c["source"]) for c in code)
    venv_python = "/content/py311/bin/python"
    assert f"PYTHONHASHSEED=0 {venv_python} main.py train --profile full" in sources
    assert "uv venv /content/py311 --python 3.11" in sources
    assert f"uv pip install --python {venv_python} -r" in sources
    assert "--no-emit-package torch" in sources
    # torch si installa a parte; la versione si legge dal lock, mai letterale.
    assert f"uv pip install --python {venv_python} torch=={{TORCH_VERSION}}" in sources
    assert "tomllib" not in sources
    assert '"reports/training_full.json"' in sources
    markdown = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"
    )
    assert "Non salvare il notebook su GitHub da Colab" in markdown
    assert "--no-emit-project" in sources
    url = re.search(r'^REPO_URL = "([^"]+)"$', sources, re.MULTILINE)
    assert url is not None
    assert url.group(1).startswith("https://github.com/yolandafrandina/")
    assert url.group(1).endswith(".git")
    assert re.search(r"^COMMIT = ", sources, re.MULTILINE)
    assert "torch.cuda.is_available()" in sources


def test_notebook_torch_version_matches_the_lock() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    config_cell = next(
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code" and "REPO_URL = " in "".join(c["source"])
    )
    found = re.search(r'^TORCH_VERSION = "([^"]+)"', config_cell, re.M)
    assert found is not None
    lock = tomllib.loads((config.PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {
        p["version"]
        for p in lock["package"]
        if p["name"] == "torch" and p["source"].get("registry") == PYPI_REGISTRY
    }
    assert versions == {found.group(1)}
