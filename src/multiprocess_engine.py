"""Motore multiprocesso: predizione di baseline e fine-tuned su più worker.

Le frasi si dividono in shard contigui (uno per worker); ogni worker chiama
``predict_scored`` sul proprio shard e il coordinatore ricompone il risultato
nell'ordine dell'input. I confini degli shard sono multipli di ``batch_size``
e ogni worker usa 1 thread torch: così i batch sono gli stessi di una
predizione unica e gli score escono identici bit a bit (ricognizione F5).

Con ``spawn`` il processo figlio reimporta il ``__main__`` del chiamante: uno
script che usa ``predict_parallel`` deve stare sotto ``if __name__ == "__main__"``.
"""

import math
import multiprocessing
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from gliner import GLiNER

from src import config
from src.data_ingestion import Sentence
from src.evaluator import AlignmentError
from src.model_wrapper import (
    ScoredSpan,
    load_model,
    predict_scored,
    validate_label_prompts,
)
from src.trainer import load_finetuned, seed_everything

Predictions = dict[int, list[ScoredSpan]]


class EngineParameterError(ValueError):
    """``num_workers`` o ``batch_size`` fuori dai limiti, o specifica incoerente."""


class WorkerCrashError(RuntimeError):
    """Un worker è terminato in modo anomalo (modello non caricato, memoria)."""


@dataclass(frozen=True)
class ModelSpec:
    """Come un worker carica il suo modello (picklabile, senza pesi dentro).

    Attributes:
        kind: ``"baseline"`` o ``"finetuned"``.
        weights_dir: Cartella dei pesi, obbligatoria solo per ``"finetuned"``.
    """

    kind: Literal["baseline", "finetuned"]
    weights_dir: Path | None = None

    def __post_init__(self) -> None:
        """Controlla la coerenza tra ``kind`` e ``weights_dir``.

        Raises:
            EngineParameterError: ``kind`` sconosciuto, o ``weights_dir`` presente
                per la baseline o assente per il fine-tuned.
        """
        if self.kind not in ("baseline", "finetuned"):
            raise EngineParameterError(f"kind sconosciuto: {self.kind!r}")
        if (self.kind == "finetuned") != (self.weights_dir is not None):
            raise EngineParameterError(
                "weights_dir è obbligatoria per il fine-tuned e vietata per la baseline"
            )


# Modello del processo worker. Lo valorizza solo ``_init_worker``, una volta per
# worker: un modello da circa 1 GB non si serializza a ogni task, e ``_predict_shard``
# riceve dal coordinatore solo frasi e prompt. Nel coordinatore resta None.
_MODEL: GLiNER | None = None


def shard_bounds(
    n: int, num_workers: int, batch_size: int = config.PREDICTION_BATCH_SIZE
) -> list[tuple[int, int]]:
    """Divide ``range(n)`` in intervalli contigui ``[start, end)``, uno per worker.

    Si contano i batch, si dividono tra i worker il più equamente possibile (i
    primi ne ricevono uno in più) e i confini cadono su multipli di
    ``batch_size``, tranne la fine. Non ci sono shard vuoti: gli shard sono
    ``min(num_workers, n_batch)``.

    Args:
        n: Numero di frasi.
        num_workers: Worker richiesti, tra 1 e ``config.MAX_WORKERS``.
        batch_size: Frasi per batch (almeno 1).

    Returns:
        Gli intervalli, in ordine; lista vuota se ``n`` è 0.

    Raises:
        EngineParameterError: ``num_workers`` o ``batch_size`` non validi.
    """
    if not 1 <= num_workers <= config.MAX_WORKERS:
        raise EngineParameterError(
            f"num_workers deve essere tra 1 e {config.MAX_WORKERS}, non {num_workers}"
        )
    if batch_size < 1:
        raise EngineParameterError(f"batch_size deve essere almeno 1, non {batch_size}")
    n_batches = math.ceil(n / batch_size)
    shards = min(num_workers, n_batches)
    bounds: list[tuple[int, int]] = []
    start = 0
    for k in range(shards):
        batches = n_batches // shards + (1 if k < n_batches % shards else 0)
        end = min(start + batches * batch_size, n)
        bounds.append((start, end))
        start = end
    return bounds


def merge_shards(
    sentences: Sequence[Sentence],
    bounds: Sequence[tuple[int, int]],
    results: Sequence[Mapping[int, list[ScoredSpan]]],
) -> Predictions:
    """Ricompone i risultati degli shard nell'ordine delle frasi in input.

    Funzione pura: non avvia processi. Il dict esce nell'ordine dell'input, non
    in ordine di indice (``Sentence.index`` non è crescente nel subset).

    Args:
        sentences: Tutte le frasi, nell'ordine dell'input.
        bounds: Intervalli di ``shard_bounds``.
        results: Un risultato per shard, nello stesso ordine di ``bounds``.

    Returns:
        Mappa ``Sentence.index`` → span, nell'ordine di ``sentences``.

    Raises:
        AlignmentError: Le chiavi di uno shard non sono esattamente gli indici
            delle sue frasi, o ci sono indici duplicati tra gli shard.
    """
    if len(bounds) != len(results):
        raise AlignmentError(f"{len(results)} risultati per {len(bounds)} shard")
    merged: Predictions = {}
    for (start, end), result in zip(bounds, results, strict=True):
        expected = {s.index for s in sentences[start:end]}
        if set(result) != expected:
            problems = [
                f"indici {what} {sorted(indices)}"
                for what, indices in (
                    ("mancanti", expected - set(result)),
                    ("in più", set(result) - expected),
                )
                if indices
            ]
            raise AlignmentError(f"shard [{start}, {end}): {', '.join(problems)}")
        merged.update(result)
    if len(merged) != len(sentences):
        raise AlignmentError("indici duplicati tra gli shard")
    return {s.index: merged[s.index] for s in sentences}


def _init_worker(spec: ModelSpec) -> None:
    """Initializer del worker: thread torch fissi, poi carica il modello in ``_MODEL``.

    I thread (``config.WORKER_NUM_THREADS``) vanno fissati prima del caricamento:
    nel figlio spawn torch parte con 4 thread intra-op. Il caricamento è locale
    (``local_files_only=True``).

    Args:
        spec: Specifica del modello da caricare.
    """
    global _MODEL
    torch.set_num_threads(config.WORKER_NUM_THREADS)
    seed_everything()
    if spec.weights_dir is None:
        _MODEL = load_model(local_files_only=True)
    else:
        _MODEL = load_finetuned(spec.weights_dir, local_files_only=True)


def _predict_shard(
    task: tuple[Sequence[Sentence], Mapping[str, str], float, int],
) -> Predictions:
    """Predice uno shard con il modello del worker.

    Args:
        task: Frasi dello shard, dizionario dei prompt, soglia e ``batch_size``.

    Returns:
        L'output di ``predict_scored`` sullo shard.

    Raises:
        RuntimeError: Chiamata in un processo senza ``_init_worker``.
    """
    if _MODEL is None:
        raise RuntimeError("modello non caricato: manca _init_worker")
    sentences, label_prompts, threshold, batch_size = task
    return predict_scored(
        _MODEL,
        sentences,
        label_prompts,
        threshold=threshold,
        batch_size=batch_size,
    )


def predict_parallel(
    sentences: Sequence[Sentence],
    label_prompts: Mapping[str, str],
    model_spec: ModelSpec,
    *,
    threshold: float,
    batch_size: int = config.PREDICTION_BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> Predictions:
    """Come ``predict_scored``, su più processi: stesso input, stesso output.

    Anche con 1 worker si usa il pool, per avere lo stesso percorso di codice.
    Il pool è un ``ProcessPoolExecutor`` e non un ``multiprocessing.Pool``: se
    l'initializer di un worker solleva (pesi alterati, modello assente), il
    ``Pool`` rilancia i worker all'infinito e ``map`` non ritorna mai, mentre
    l'executor marca il pool rotto (concurrent/futures/process.py:240-243).

    Args:
        sentences: Frasi da predire (mai quelle del test).
        label_prompts: Dizionario codice → prompt.
        model_spec: Modello da caricare in ogni worker.
        threshold: Soglia di gliner (confronto stretto).
        batch_size: Frasi per batch; deve restare fisso per avere score identici.
        num_workers: Worker, tra 1 e ``config.MAX_WORKERS``.

    Returns:
        Mappa ``Sentence.index`` → span, nell'ordine di ``sentences``.

    Raises:
        EngineParameterError: ``num_workers`` o ``batch_size`` non validi.
        LabelPromptError: Dizionario non valido.
        AlignmentError: Indici duplicati tra le frasi, o shard non allineato.
        FileNotFoundError: ``model_spec.weights_dir`` non esiste.
        WorkerCrashError: Un worker è terminato in modo anomalo (ad esempio
            caricamento del modello fallito o memoria esaurita); la causa
            originale è nel log del worker su stderr e ``__cause__`` è il
            ``BrokenProcessPool``.
    """
    bounds = shard_bounds(len(sentences), num_workers, batch_size)
    validate_label_prompts(label_prompts)
    counts = Counter(s.index for s in sentences)
    duplicates = sorted(i for i, n in counts.items() if n > 1)
    if duplicates:
        raise AlignmentError(f"indici duplicati tra le frasi: {duplicates}")
    weights_dir = model_spec.weights_dir
    if weights_dir is not None and not weights_dir.is_dir():
        raise FileNotFoundError(f"{weights_dir}: cartella assente")
    if not bounds:
        return {}
    tasks = [
        (sentences[start:end], label_prompts, threshold, batch_size)
        for start, end in bounds
    ]
    context = multiprocessing.get_context(config.START_METHOD)
    try:
        with ProcessPoolExecutor(
            max_workers=len(bounds),
            mp_context=context,
            initializer=_init_worker,
            initargs=(model_spec,),
        ) as executor:
            results = list(executor.map(_predict_shard, tasks))
    except BrokenProcessPool as exc:
        raise WorkerCrashError(
            "un worker è terminato in modo anomalo (cause possibili: caricamento "
            "del modello fallito, memoria esaurita); la causa originale è nel "
            "log del worker su stderr. "
            f"Modello: {model_spec.kind}, weights_dir: {model_spec.weights_dir}"
        ) from exc
    return merge_shards(sentences, bounds, results)
