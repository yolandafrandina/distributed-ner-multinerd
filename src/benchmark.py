"""Misure di cache, speedup e throughput (solo sul validation, mai sul test).

Il modello misurato è la baseline: ha la stessa architettura del fine-tuned, e
i tempi non dipendono dai pesi. Ogni misura ripete ``BENCHMARK_REPETITIONS``
volte; le configurazioni si alternano dentro la ripetizione con l'ordine ruotato
di una posizione a ogni ripetizione, così la deriva termica si distribuisce su
tutte. Prima di ogni esecuzione si registra il carico della CPU e la RAM
disponibile. Si riporta la mediana (``statistics.median``).

Per lo speedup il riferimento è un processo con ``BENCHMARK_REFERENCE_THREADS``
thread torch; il suo tempo "totale" è caricamento più predizione, quello del
motore è la durata dell'intera chiamata (avvio dei worker e caricamento dei
modelli compresi), la "sola predizione" è il massimo dei tempi di
``predict_scored`` tra gli shard.
"""

import csv
import gc
import json
import logging
import platform
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import psutil
import torch
from gliner import __version__ as gliner_version

from src import config
from src.caching_manager import predict_cached
from src.data_ingestion import (
    Sentence,
    build_subsets,
    download_split_files,
    load_splits,
)
from src.model_wrapper import load_model, predict_scored
from src.multiprocess_engine import ModelSpec, predict_parallel_with_stats
from src.trainer import seed_everything

logger = logging.getLogger(__name__)

Row = dict[str, str | int | float | bool | None]

_VALIDATION = "validation"
_COMMON_COLUMNS = ("repetition", "config", "started_at", "cpu_percent", "available_mib")
RUN_COLUMNS: dict[str, tuple[str, ...]] = {
    "cache": (*_COMMON_COLUMNS, "seconds", "identical_to_cold"),
    "speedup": (
        *_COMMON_COLUMNS,
        "load_seconds",
        "total_seconds",
        "predict_seconds",
        "identical_to_first_engine_run",
    ),
    "batch": (*_COMMON_COLUMNS, "batch_size", "seconds", "sentences_per_second"),
}
SUMMARY_COLUMNS: dict[str, tuple[str, ...]] = {
    "cache": ("config", "median_seconds", "speedup_vs_cold"),
    "speedup": (
        "config",
        "median_total_seconds",
        "median_predict_seconds",
        "speedup_total_vs_1_worker",
        "speedup_predict_vs_1_worker",
        "speedup_total_vs_reference",
        "speedup_predict_vs_reference",
    ),
    "batch": ("config", "median_seconds", "median_sentences_per_second"),
}
SHARD_COLUMNS = (
    "repetition",
    "config",
    "shard",
    "start",
    "stop",
    "pid",
    "predict_seconds",
)
COLD = "cold"
WARM = "warm"
ONE_WORKER = "workers_1"


def reference_config() -> str:
    """Nome della configurazione di riferimento (1 processo, N thread)."""
    return f"reference_{config.BENCHMARK_REFERENCE_THREADS}threads"


def rotated_orders(configs: Sequence[str], repetitions: int) -> list[list[str]]:
    """Ordine delle configurazioni in ogni ripetizione, ruotato di uno ogni volta.

    Args:
        configs: Configurazioni, nell'ordine della ripetizione 0.
        repetitions: Numero di ripetizioni.

    Returns:
        Una lista per ripetizione; la ripetizione ``r`` parte dalla
        configurazione ``r`` modulo il numero di configurazioni.
    """
    n = len(configs)
    return [list(configs[r % n :]) + list(configs[: r % n]) for r in range(repetitions)]


def sample_load() -> dict[str, float]:
    """Carico della CPU (campione di ``BENCHMARK_CPU_SAMPLE_SECONDS``) e RAM libera.

    Returns:
        ``cpu_percent`` (sistema, su tutti i core) e ``available_mib``.
    """
    cpu = psutil.cpu_percent(interval=config.BENCHMARK_CPU_SAMPLE_SECONDS)
    return {
        "cpu_percent": cpu,
        "available_mib": psutil.virtual_memory().available / 2**20,
    }


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def machine_info() -> dict[str, object]:
    """Descrizione della macchina e delle versioni, da registrare una volta."""
    return {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_mib": psutil.virtual_memory().total / 2**20,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "gliner": gliner_version,
        "psutil": psutil.__version__,
        "started_at": _now(),
    }


def median_by_config(
    rows: Sequence[Row], columns: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Mediana di ogni colonna per configurazione, nell'ordine di prima comparsa.

    Args:
        rows: Righe delle esecuzioni, con la chiave ``config``.
        columns: Colonne numeriche di cui calcolare la mediana.

    Returns:
        ``config`` → colonna → mediana.
    """
    values: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        per_column = values.setdefault(str(row["config"]), {c: [] for c in columns})
        for column in columns:
            per_column[column].append(float(row[column] or 0.0))
    return {
        name: {c: statistics.median(v) for c, v in per_column.items()}
        for name, per_column in values.items()
    }


def summarize_cache(rows: Sequence[Row]) -> list[Row]:
    """Mediane di cache fredda e calda, con lo speedup rispetto alla fredda."""
    medians = median_by_config(rows, ("seconds",))
    cold = medians[COLD]["seconds"]
    return [
        {
            "config": name,
            "median_seconds": m["seconds"],
            "speedup_vs_cold": cold / m["seconds"],
        }
        for name, m in medians.items()
    ]


def summarize_speedup(rows: Sequence[Row]) -> list[Row]:
    """Mediane e speedup rispetto a 1 worker e al riferimento, totale e predizione.

    Lo speedup è il tempo mediano della base diviso quello della configurazione.
    """
    medians = median_by_config(rows, ("total_seconds", "predict_seconds"))
    one = medians[ONE_WORKER]
    ref = medians[reference_config()]
    summary: list[Row] = []
    for name, m in medians.items():
        total, predict = m["total_seconds"], m["predict_seconds"]
        summary.append(
            {
                "config": name,
                "median_total_seconds": total,
                "median_predict_seconds": predict,
                "speedup_total_vs_1_worker": one["total_seconds"] / total,
                "speedup_predict_vs_1_worker": one["predict_seconds"] / predict,
                "speedup_total_vs_reference": ref["total_seconds"] / total,
                "speedup_predict_vs_reference": ref["predict_seconds"] / predict,
            }
        )
    return summary


def summarize_batch(rows: Sequence[Row]) -> list[Row]:
    """Mediane del tempo e del throughput (frasi al secondo) per batch."""
    medians = median_by_config(rows, ("seconds", "sentences_per_second"))
    return [
        {
            "config": name,
            "median_seconds": m["seconds"],
            "median_sentences_per_second": m["sentences_per_second"],
        }
        for name, m in medians.items()
    ]


@dataclass
class Outcome:
    """Risultato di una misura: righe delle esecuzioni, riepilogo e shard."""

    runs: list[Row] = field(default_factory=list)
    summary: list[Row] = field(default_factory=list)
    shards: list[Row] = field(default_factory=list)


def _prompts() -> dict[str, str]:
    return dict(config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE])


def _begin(repetition: int, name: str) -> Row:
    """Riga iniziale di un'esecuzione: carico prima, poi orario di avvio."""
    load = sample_load()
    return {
        "repetition": repetition,
        "config": name,
        "started_at": _now(),
        "cpu_percent": load["cpu_percent"],
        "available_mib": load["available_mib"],
    }


def measure_cache(sentences: Sequence[Sentence], repetitions: int) -> Outcome:
    """Cache fredda e calda con ``predict_cached``, in una cartella nuova a ogni volta.

    Args:
        sentences: Frasi del validation.
        repetitions: Ripetizioni.

    Returns:
        Righe delle esecuzioni (con l'identità dell'uscita calda con la fredda)
        e riepilogo.
    """
    spec = ModelSpec(config.BASELINE_NAME)
    prompts = _prompts()
    outcome = Outcome()
    for repetition in range(1, repetitions + 1):
        with tempfile.TemporaryDirectory() as tmp:
            cold_result = None
            for name in (COLD, WARM):
                row = _begin(repetition, name)
                start = time.perf_counter()
                result = predict_cached(
                    sentences,
                    prompts,
                    spec,
                    threshold=config.BASE_THRESHOLD,
                    num_workers=config.NUM_WORKERS,
                    use_cache=True,
                    cache_dir=Path(tmp),
                )
                row["seconds"] = time.perf_counter() - start
                if name == COLD:
                    cold_result = result
                    row["identical_to_cold"] = None
                else:
                    row["identical_to_cold"] = result == cold_result
                outcome.runs.append(row)
                logger.info("cache r%d %s: %.2f s", repetition, name, row["seconds"])
    outcome.summary = summarize_cache(outcome.runs)
    return outcome


def _run_reference(sentences: Sequence[Sentence]) -> tuple[float, float]:
    """Un processo con ``BENCHMARK_REFERENCE_THREADS`` thread: (carica, predice)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(config.BENCHMARK_REFERENCE_THREADS)
    model = None
    try:
        start = time.perf_counter()
        model = load_model(local_files_only=True)
        loaded = time.perf_counter()
        predict_scored(model, sentences, _prompts(), threshold=config.BASE_THRESHOLD)
        done = time.perf_counter()
    finally:
        del model
        gc.collect()
        torch.set_num_threads(previous)
    return loaded - start, done - loaded


def measure_speedup(sentences: Sequence[Sentence], repetitions: int) -> Outcome:
    """Riferimento a 4 thread e motore con 1/2/4 worker, a cache disattivata.

    Args:
        sentences: Frasi del validation.
        repetitions: Ripetizioni.

    Returns:
        Righe delle esecuzioni, riepilogo e pid/tempi per shard.
    """
    spec = ModelSpec(config.BASELINE_NAME)
    prompts = _prompts()
    reference = reference_config()
    workers_of = {f"workers_{w}": w for w in config.BENCHMARK_WORKERS}
    configs = [reference, *workers_of]
    outcome = Outcome()
    first_engine_result = None
    for repetition, order in enumerate(rotated_orders(configs, repetitions), start=1):
        for name in order:
            row = _begin(repetition, name)
            if name == reference:
                load_seconds, predict_seconds = _run_reference(sentences)
                row["load_seconds"] = load_seconds
                row["predict_seconds"] = predict_seconds
                row["total_seconds"] = load_seconds + predict_seconds
                row["identical_to_first_engine_run"] = None
            else:
                start = time.perf_counter()
                result, stats = predict_parallel_with_stats(
                    sentences,
                    prompts,
                    spec,
                    threshold=config.BASE_THRESHOLD,
                    num_workers=workers_of[name],
                )
                row["total_seconds"] = time.perf_counter() - start
                row["load_seconds"] = None
                row["predict_seconds"] = max(s.predict_seconds for s in stats)
                if first_engine_result is None:
                    first_engine_result = result
                row["identical_to_first_engine_run"] = result == first_engine_result
                for shard in stats:
                    outcome.shards.append(
                        {
                            "repetition": repetition,
                            "config": name,
                            "shard": shard.shard,
                            "start": shard.start,
                            "stop": shard.stop,
                            "pid": shard.pid,
                            "predict_seconds": shard.predict_seconds,
                        }
                    )
            outcome.runs.append(row)
            logger.info(
                "speedup r%d %s: totale %.2f s, predizione %.2f s",
                repetition,
                name,
                row["total_seconds"],
                row["predict_seconds"],
            )
    outcome.summary = summarize_speedup(outcome.runs)
    return outcome


def measure_batch(sentences: Sequence[Sentence], repetitions: int) -> Outcome:
    """Throughput al variare del batch: in-process, 1 thread, modello caricato prima.

    Args:
        sentences: Frasi del validation (le prime ``BENCHMARK_BATCH_SENTENCES``).
        repetitions: Ripetizioni.

    Returns:
        Righe delle esecuzioni e riepilogo.
    """
    prompts = _prompts()
    sizes = {f"batch_{b}": b for b in config.BENCHMARK_BATCH_SIZES}
    outcome = Outcome()
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    model = None
    try:
        model = load_model(local_files_only=True)
        for repetition, order in enumerate(
            rotated_orders(list(sizes), repetitions), start=1
        ):
            for name in order:
                row = _begin(repetition, name)
                start = time.perf_counter()
                predict_scored(
                    model,
                    sentences,
                    prompts,
                    threshold=config.BASE_THRESHOLD,
                    batch_size=sizes[name],
                )
                seconds = time.perf_counter() - start
                row["batch_size"] = sizes[name]
                row["seconds"] = seconds
                row["sentences_per_second"] = len(sentences) / seconds
                outcome.runs.append(row)
                logger.info(
                    "batch r%d %s: %.2f s (%.1f frasi/s)",
                    repetition,
                    name,
                    seconds,
                    row["sentences_per_second"],
                )
    finally:
        del model
        gc.collect()
        torch.set_num_threads(previous)
    outcome.summary = summarize_batch(outcome.runs)
    return outcome


def _format(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_format(row.get(c)) for c in columns])


def _write_machine(path: Path, names: Sequence[str], info: dict[str, object]) -> None:
    """Aggiunge la macchina per le misure date, senza perdere le altre voci."""
    known: dict[str, object] = {}
    if path.exists():
        known = json.loads(path.read_text(encoding="utf-8"))
    known.update({name: info for name in names})
    path.write_text(
        json.dumps(known, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _validation_subset() -> list[Sentence]:
    """Le 500 frasi del validation; il test non si carica."""
    files = download_split_files()
    splits = load_splits({_VALIDATION: files[_VALIDATION]})
    return build_subsets(splits, names=(_VALIDATION,))[_VALIDATION]


_MEASURES: dict[str, Callable[[Sequence[Sentence], int], Outcome]] = {
    "cache": measure_cache,
    "speedup": measure_speedup,
    "batch": measure_batch,
}


def run_benchmarks(
    only: str | None = None, *, reports_dir: Path = config.REPORTS_DIR
) -> list[Path]:
    """Esegue le misure e scrive i file in ``reports_dir``.

    Ogni misura scrive solo i propri file (``benchmark_<nome>_runs.csv``,
    ``benchmark_<nome>_summary.csv``, e per lo speedup anche
    ``benchmark_speedup_shards.csv``); ``benchmark_machine.json`` ha una voce
    per misura e aggiorna solo quelle eseguite.

    Args:
        only: Una sola misura di ``config.BENCHMARK_NAMES``; None per tutte.
        reports_dir: Cartella di destinazione (creata se manca).

    Returns:
        I percorsi scritti.

    Raises:
        ValueError: ``only`` non è una misura nota.
    """
    names = config.BENCHMARK_NAMES if only is None else (only,)
    unknown = [n for n in names if n not in _MEASURES]
    if unknown:
        raise ValueError(f"misura sconosciuta: {unknown}")
    seed_everything()
    info = machine_info()
    logger.info("macchina: %s", json.dumps(info, ensure_ascii=False))
    subset = _validation_subset()
    reports_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    machine = reports_dir / config.BENCHMARK_MACHINE_FILE
    _write_machine(machine, names, info)
    written.append(machine)
    for name in names:
        size = (
            config.BENCHMARK_BATCH_SENTENCES
            if name == "batch"
            else config.BENCHMARK_SENTENCES
        )
        logger.info("misura %s su %d frasi", name, size)
        outcome = _MEASURES[name](subset[:size], config.BENCHMARK_REPETITIONS)
        runs = reports_dir / config.BENCHMARK_RUNS_FILE_TEMPLATE.format(name=name)
        summary = reports_dir / config.BENCHMARK_SUMMARY_FILE_TEMPLATE.format(name=name)
        _write_csv(runs, RUN_COLUMNS[name], outcome.runs)
        _write_csv(summary, SUMMARY_COLUMNS[name], outcome.summary)
        written += [runs, summary]
        if name == "speedup":
            shards = reports_dir / config.BENCHMARK_SHARDS_FILE
            _write_csv(shards, SHARD_COLUMNS, outcome.shards)
            written.append(shards)
    return written
