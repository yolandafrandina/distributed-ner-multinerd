"""Fine-tuning di GLiNER con encoder congelato, salvataggio e caricamento dei pesi.

Si addestrano solo i parametri con ``requires_grad`` (``load_model`` congela
l'encoder di testo): sono gli unici salvati, in un file safetensors con un JSON
di metadati accanto. Il modello fine-tuned si ricostruisce caricando il
checkpoint base alla revisione fissata e sovrapponendo quei pesi
(``load_finetuned``). La logica di training sta qui; ``main.py`` è il CLI.
"""

import hashlib
import json
import math
import os
import platform
import random
import shutil
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from gliner import GLiNER
from gliner import __version__ as gliner_version
from gliner.training import Trainer, TrainingArguments
from safetensors.torch import load_file, save_file

from src import config
from src.data_ingestion import (
    Sentence,
    build_subsets,
    download_split_files,
    load_splits,
    to_gliner_example,
)
from src.model_wrapper import _ENCODER_COMPONENT, load_model

_HASH_CHUNK = 1 << 20


class WeightsIntegrityError(ValueError):
    """Lo SHA-256 dei pesi non coincide con quello dei metadati."""


class WeightsKeysError(ValueError):
    """Chiavi dei pesi incompatibili con il modello (in più o mancanti)."""


class DownloadIntegrityError(ValueError):
    """Lo SHA-256 del file scaricato non coincide con quello atteso."""


class ReleaseNotConfiguredError(RuntimeError):
    """URL o SHA-256 della Release non ancora impostati in config."""


@dataclass(frozen=True)
class TrainOutcome:
    """Risultato di ``fine_tune``.

    Attributes:
        model: Modello addestrato (in memoria).
        trainer: Il Trainer restituito da ``GLiNER.train_model``.
        eval_history: Una voce ``{"epoch", "eval_loss"}`` per valutazione,
            epoca 0 (prima del training) compresa.
        train_runtime: Secondi di ``Trainer.train`` riportati da transformers.
        step_seconds_mean_derived: Secondi medi per passo, derivati dai log:
            ``(train_runtime - somma degli eval_runtime) / global_step``.
            Include il logging e il resto del ciclo di training; esclude le
            valutazioni.
    """

    model: GLiNER
    trainer: Trainer
    eval_history: list[dict[str, float]]
    train_runtime: float
    step_seconds_mean_derived: float


def seed_everything(seed: int = config.SEED) -> None:
    """Fissa il seed di random, numpy e torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def hyperparameters() -> dict[str, Any]:
    """Iperparametri di training, tutti letti da ``config``.

    Le chiavi sono i nomi degli argomenti di ``create_training_args`` e dei
    campi di ``TrainingArguments`` di gliner: lo stesso dizionario costruisce
    gli argomenti e va nei metadati.

    Returns:
        Dizionario nome → valore, escluse epoche, cartella di output e device.
    """
    return {
        "learning_rate": config.LEARNING_RATE,
        "others_lr": config.OTHERS_LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY,
        "others_weight_decay": config.OTHERS_WEIGHT_DECAY,
        "lr_scheduler_type": config.LR_SCHEDULER_TYPE,
        "warmup_ratio": config.WARMUP_RATIO,
        "warmup_steps": config.WARMUP_STEPS,
        "optim": config.OPTIMIZER,
        "max_grad_norm": config.MAX_GRAD_NORM,
        "per_device_train_batch_size": config.TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": config.EVAL_BATCH_SIZE,
        "max_steps": config.MAX_STEPS,
        "masking": config.MASKING,
        "negatives": config.NEGATIVES,
        "loss_type": config.LOSS_TYPE,
        "focal_loss_alpha": config.FOCAL_LOSS_ALPHA,
        "focal_loss_gamma": config.FOCAL_LOSS_GAMMA,
        "loss_reduction": config.LOSS_REDUCTION,
        "fp16": config.FP16,
        "bf16": config.BF16,
        "dataloader_num_workers": config.DATALOADER_NUM_WORKERS,
        "seed": config.SEED,
        "data_seed": config.DATA_SEED,
        "save_strategy": config.SAVE_STRATEGY,
        "eval_strategy": config.EVAL_STRATEGY,
        "eval_on_start": config.EVAL_ON_START,
        "logging_strategy": config.LOGGING_STRATEGY,
        "report_to": config.REPORT_TO,
    }


def build_training_args(
    model: GLiNER, output_dir: Path, epochs: int
) -> TrainingArguments:
    """Costruisce i ``TrainingArguments`` con i valori di ``config``.

    ``create_training_args`` è un classmethod: si chiama su ``type(model)``
    (gliner 0.2.30, model.py:2544).

    Args:
        model: Modello da addestrare (ne serve solo il tipo).
        output_dir: Cartella richiesta da transformers (nessun file scritto,
            ``save_strategy`` è "no").
        epochs: Numero di epoche.

    Returns:
        Gli argomenti di training; su CPU se non c'è una GPU.
    """
    return type(model).create_training_args(
        output_dir=output_dir,
        num_train_epochs=epochs,
        use_cpu=not torch.cuda.is_available(),
        **hyperparameters(),
    )


def trainable_state(model: GLiNER) -> dict[str, torch.Tensor]:
    """Copie su CPU dei soli parametri con ``requires_grad``, per nome."""
    return {
        name: param.detach().cpu().clone().contiguous()
        for name, param in model.model.named_parameters()
        if param.requires_grad
    }


def fine_tune(
    train: Sequence[Sentence],
    validation: Sequence[Sentence],
    epochs: int,
    output_dir: Path,
    *,
    label_prompts: Mapping[str, str] | None = None,
    local_files_only: bool = False,
) -> TrainOutcome:
    """Addestra il modello base con encoder congelato.

    Fissa i seed prima di creare il modello. La loss di validation è misurata
    prima del training (epoca 0, ``eval_on_start``) e a ogni epoca. Usa
    ``GLiNER.train_model`` (model.py:2640). Non salva nulla.

    Args:
        train: Frasi di training.
        validation: Frasi di validation (mai quelle del test).
        epochs: Numero di epoche.
        output_dir: Cartella di lavoro di transformers (nessun checkpoint).
        label_prompts: Dizionario codice → prompt (default: simple/en).
        local_files_only: Se True non usa la rete per il checkpoint.

    Returns:
        Il risultato, con la cronologia della loss di validation.
    """
    prompts = (
        label_prompts or config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
    )
    seed_everything()
    model = load_model(local_files_only=local_files_only)
    trainer = model.train_model(
        [to_gliner_example(s, prompts) for s in train],
        [to_gliner_example(s, prompts) for s in validation],
        training_args=build_training_args(model, output_dir, epochs),
        freeze_components=[_ENCODER_COMPONENT],
    )
    log = trainer.state.log_history
    history = [
        {"epoch": float(entry["epoch"]), "eval_loss": float(entry["eval_loss"])}
        for entry in log
        if "eval_loss" in entry
    ]
    runtime = next(
        float(entry["train_runtime"]) for entry in log if "train_runtime" in entry
    )
    eval_seconds = math.fsum(
        float(entry["eval_runtime"]) for entry in log if "eval_runtime" in entry
    )
    mean_step = (runtime - eval_seconds) / trainer.state.global_step
    return TrainOutcome(model, trainer, history, runtime, mean_step)


def sha256_file(path: Path) -> str:
    """SHA-256 esadecimale del contenuto di un file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Scrive un file di testo via file temporaneo + ``os.replace``."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _device_info() -> dict[str, Any]:
    """Device usato e numero di thread di torch."""
    if torch.cuda.is_available():
        device = torch.cuda.get_device_name(0)
    else:
        device = "cpu"
    return {"device": device, "num_threads": torch.get_num_threads()}


def save_trainable(
    model: GLiNER,
    output_dir: Path,
    *,
    profile: str,
    n_train: int,
    n_validation: int,
    epochs: int,
    eval_history: Sequence[Mapping[str, float]],
    train_runtime: float,
) -> tuple[Path, Path]:
    """Salva i parametri addestrabili e i metadati, con scritture atomiche.

    Args:
        model: Modello addestrato.
        output_dir: Cartella di destinazione (creata se manca).
        profile: Nome del profilo di training.
        n_train: Frasi di train usate.
        n_validation: Frasi di validation usate.
        epochs: Epoche eseguite.
        eval_history: Loss di validation per epoca (epoca 0 compresa).
        train_runtime: Secondi di training.

    Returns:
        I percorsi di pesi e metadati.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    state = trainable_state(model)
    weights = output_dir / config.TRAINABLE_WEIGHTS_FILE
    tmp = weights.with_name(weights.name + ".tmp")
    try:
        save_file(state, str(tmp))
        digest = sha256_file(tmp)
        os.replace(tmp, weights)
    finally:
        tmp.unlink(missing_ok=True)
    metadata = {
        "model_id": config.MODEL_ID,
        "model_revision": config.MODEL_REVISION,
        "profile": profile,
        "n_train_sentences": n_train,
        "n_validation_sentences": n_validation,
        "epochs": epochs,
        "hyperparameters": hyperparameters(),
        "seed": config.SEED,
        "tensor_names": list(state),
        "n_tensors": len(state),
        "n_parameters": sum(t.numel() for t in state.values()),
        "weights_sha256": digest,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gliner_version": gliner_version,
        **_device_info(),
        "train_runtime": train_runtime,
        "eval_loss": list(eval_history),
    }
    meta_path = output_dir / config.TRAINING_METADATA_FILE
    _atomic_write_text(
        meta_path, json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    return weights, meta_path


def read_training_metadata(weights_dir: Path) -> dict[str, Any]:
    """Legge ``training_metadata.json`` dalla cartella dei pesi."""
    path = weights_dir / config.TRAINING_METADATA_FILE
    return json.loads(path.read_text(encoding="utf-8"))


def load_finetuned(weights_dir: Path, *, local_files_only: bool = False) -> GLiNER:
    """Ricostruisce il modello fine-tuned: checkpoint base + pesi addestrati.

    Lo SHA-256 del file si verifica prima di caricare il modello (è la prova
    più economica). Le chiavi mancanti devono essere esattamente i parametri
    dell'encoder, congelato da ``load_model``; non devono essercene in più.

    Args:
        weights_dir: Cartella con pesi e metadati.
        local_files_only: Se True non usa la rete per il checkpoint.

    Returns:
        Il modello, in eval e con l'encoder congelato.

    Raises:
        WeightsIntegrityError: Lo SHA-256 non coincide con i metadati.
        WeightsKeysError: Chiavi in più, o mancanti diverse dall'encoder.
    """
    weights = weights_dir / config.TRAINABLE_WEIGHTS_FILE
    expected = read_training_metadata(weights_dir)["weights_sha256"]
    actual = sha256_file(weights)
    if actual != expected:
        raise WeightsIntegrityError(f"{weights}: SHA-256 {actual}, atteso {expected}")
    model = load_model(
        config.MODEL_ID, config.MODEL_REVISION, local_files_only=local_files_only
    )
    frozen = {n for n, p in model.model.named_parameters() if not p.requires_grad}
    result = model.model.load_state_dict(load_file(str(weights)), strict=False)
    if result.unexpected_keys:
        raise WeightsKeysError(f"chiavi in più: {sorted(result.unexpected_keys)}")
    if set(result.missing_keys) != frozen:
        diff = sorted(set(result.missing_keys) ^ frozen)
        raise WeightsKeysError(
            f"le chiavi mancanti non sono i soli parametri dell'encoder: {diff}"
        )
    model.eval()
    return model


def download_weights(url: str, dest: Path, sha256: str) -> Path:
    """Scarica un file verificandone lo SHA-256, con scrittura atomica.

    Args:
        url: Indirizzo (http, https o file).
        dest: File di destinazione; la cartella viene creata se manca.
        sha256: SHA-256 esadecimale atteso.

    Returns:
        ``dest``.

    Raises:
        DownloadIntegrityError: Lo SHA-256 non coincide; nessun file resta.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.urlopen(url) as response,
        ):
            while chunk := response.read(_HASH_CHUNK):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise DownloadIntegrityError(
                f"{url}: SHA-256 {digest.hexdigest()}, atteso {sha256}"
            )
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def download_release_weights(dest_dir: Path) -> Path:
    """Scarica pesi e metadati della Release configurati in ``config``.

    I due file passano da una cartella di appoggio dentro ``dest_dir`` e vengono
    spostati solo quando entrambi sono scaricati e verificati: se uno fallisce,
    in ``dest_dir`` non ne resta nessuno.

    Args:
        dest_dir: Cartella di destinazione, creata se manca.

    Returns:
        Il percorso dei pesi; la cartella ``dest_dir`` si carica con
        ``load_finetuned``.

    Raises:
        ReleaseNotConfiguredError: Un URL o uno SHA-256 è ancora ``None``.
        DownloadIntegrityError: Lo SHA-256 di un file non coincide.
    """
    weights_url, weights_sha = config.WEIGHTS_URL, config.WEIGHTS_SHA256
    meta_url, meta_sha = config.METADATA_URL, config.METADATA_SHA256
    if weights_url is None or weights_sha is None:
        raise ReleaseNotConfiguredError("WEIGHTS_URL e WEIGHTS_SHA256 non impostati")
    if meta_url is None or meta_sha is None:
        raise ReleaseNotConfiguredError("METADATA_URL e METADATA_SHA256 non impostati")
    files = (
        (config.TRAINABLE_WEIGHTS_FILE, weights_url, weights_sha),
        (config.TRAINING_METADATA_FILE, meta_url, meta_sha),
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=dest_dir, prefix=".download-"))
    try:
        for name, url, sha in files:
            download_weights(url, staging / name, sha)
        for name, _, _ in files:
            os.replace(staging / name, dest_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dest_dir / config.TRAINABLE_WEIGHTS_FILE


def run_profile(
    profile_name: str,
    *,
    local_files_only: bool = False,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict[str, Any]:
    """Esegue un profilo: campiona, addestra, salva pesi, metadati e report.

    Il test split non viene né caricato né campionato.

    Args:
        profile_name: Chiave di ``config.TRAIN_PROFILES``.
        local_files_only: Se True non usa la rete per il checkpoint.
        reports_dir: Cartella del report ``training_<profilo>.json``.

    Returns:
        Il contenuto del report.
    """
    profile = config.TRAIN_PROFILES[profile_name]
    files = download_split_files()
    names = ("train", "validation")
    splits = load_splits({name: files[name] for name in names})
    subsets = build_subsets(splits, names=names)
    train = subsets["train"][: profile.n_train_sentences]
    validation = subsets["validation"]
    with tempfile.TemporaryDirectory() as work:
        outcome = fine_tune(
            train,
            validation,
            profile.epochs,
            Path(work),
            local_files_only=local_files_only,
        )
    weights, metadata = save_trainable(
        outcome.model,
        profile.output_dir,
        profile=profile_name,
        n_train=len(train),
        n_validation=len(validation),
        epochs=profile.epochs,
        eval_history=outcome.eval_history,
        train_runtime=outcome.train_runtime,
    )
    report = {
        "profile": profile_name,
        "n_train_sentences": len(train),
        "n_validation_sentences": len(validation),
        "epochs": profile.epochs,
        "n_steps": outcome.trainer.state.global_step,
        "train_runtime": outcome.train_runtime,
        "step_seconds_mean_derived": outcome.step_seconds_mean_derived,
        "eval_loss": outcome.eval_history,
        "eval_loss_improved": (
            outcome.eval_history[-1]["eval_loss"] < outcome.eval_history[0]["eval_loss"]
        ),
        "weights_bytes": weights.stat().st_size,
        "weights_sha256": sha256_file(weights),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / config.TRAINING_REPORT_TEMPLATE.format(
        profile=profile_name
    )
    _atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    print(f"scritti: {weights}\n         {metadata}\n         {report_path}")
    return report
