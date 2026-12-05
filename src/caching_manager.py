"""Cache su disco delle predizioni grezze, davanti a ``predict_parallel``.

Step memoization (F4): gli ``ScoredSpan`` prodotti a ``config.BASE_THRESHOLD``
per un modello, un dizionario di etichette e un elenco di frasi si salvano in un
file JSON il cui nome è lo SHA-256 dei componenti che li determinano. Con un hit
il pool di processi non parte. Un file per chiave; nessuna scadenza né pulizia:
cambiando un componente cambia la chiave. ``num_workers`` non è nella chiave
perché il risultato è identico al variare dei worker.

Un file dal contenuto non valido o incoerente non si ricalcola in silenzio né si
sovrascrive: solleva ``CacheCorruptedError`` e si cancella a mano. Un errore di
lettura del sistema (permessi, lock) non dice nulla sul contenuto: ``OSError``
si propaga così com'è.

``predict_cached`` importa ``multiprocess_engine`` e ``trainer`` solo quando serve:
``trainer`` importa ``atomic_write_text`` da qui, e un import in testa chiuderebbe
un ciclo.
"""

import hashlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import transformers
from gliner import __version__ as gliner_version

from src import config
from src.data_ingestion import Sentence
from src.model_wrapper import ScoredSpan, tokenizer_revision

if TYPE_CHECKING:
    from src.multiprocess_engine import ModelSpec, Predictions


class CacheCorruptedError(ValueError):
    """File di cache dal contenuto non valido o incoerente con la chiave."""


def atomic_write_text(path: Path, text: str) -> None:
    """Scrive un file di testo via file temporaneo + ``os.replace``.

    Il file temporaneo sta accanto alla destinazione (``<nome>.tmp``) e viene
    rimosso in ogni caso: o resta il file finale completo, o non resta nulla.
    Su Windows ``os.replace`` solleva ``PermissionError`` se la destinazione è
    aperta in lettura da un altro handle; non lo si gestisce, perché la cache
    scrive solo su miss, cioè quando la destinazione non esiste.

    Args:
        path: File di destinazione.
        text: Contenuto, scritto in UTF-8 con fine riga LF.
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _weights_sha256(model_spec: "ModelSpec") -> str | None:
    """SHA-256 dei pesi addestrati (``training_metadata.json``); None se baseline."""
    if model_spec.weights_dir is None:
        return None
    from src.trainer import read_training_metadata

    return str(read_training_metadata(model_spec.weights_dir)["weights_sha256"])


def cache_key_components(
    sentences: Sequence[Sentence],
    label_prompts: Mapping[str, str],
    model_spec: "ModelSpec",
    *,
    threshold: float,
    batch_size: int,
) -> dict[str, Any]:
    """Raccoglie tutto ciò che determina le predizioni, in tipi JSON nativi.

    Il numero di worker non compare: il risultato non ne dipende. Etichette e
    frasi restano liste ordinate, perché l'ordine cambia batch e quindi score.

    Args:
        sentences: Frasi da predire, nell'ordine dell'input.
        label_prompts: Dizionario codice → prompt, nell'ordine dato.
        model_spec: Modello; per il fine-tuned si legge lo SHA-256 dei pesi da
            ``training_metadata.json`` nella sua ``weights_dir``.
        threshold: Soglia di predizione.
        batch_size: Frasi per batch.

    Returns:
        Dizionario serializzabile con ``json.dumps`` senza ``default``.
    """
    return {
        "format_version": config.CACHE_FORMAT_VERSION,
        "model": {
            "kind": model_spec.kind,
            "model_id": config.MODEL_ID,
            "model_revision": config.MODEL_REVISION,
            "weights_sha256": _weights_sha256(model_spec),
        },
        "labels": [[code, prompt] for code, prompt in label_prompts.items()],
        "data": {
            "dataset_revision": config.DATASET_REVISION,
            "sentences": [[s.split, s.index] for s in sentences],
        },
        "decoding": {
            "flat_ner": config.FLAT_NER,
            "multi_label": config.MULTI_LABEL,
            "batch_size": batch_size,
            "threshold": threshold,
            "worker_num_threads": config.WORKER_NUM_THREADS,
        },
        "env": {
            "tokenizer_revision": tokenizer_revision(),
            "transformers": transformers.__version__,
            "torch": str(torch.__version__),
            "gliner": gliner_version,
            "platform": sys.platform,
        },
    }


def _dumps(obj: Any) -> str:
    """JSON canonico: chiavi ordinate, senza spazi, solo ASCII."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def cache_key(components: Mapping[str, Any]) -> str:
    """SHA-256 esadecimale della serializzazione canonica dei componenti."""
    return hashlib.sha256(_dumps(components).encode("ascii")).hexdigest()


def _fail(path: Path, problem: str) -> CacheCorruptedError:
    """Costruisce ``CacheCorruptedError`` con percorso e istruzione."""
    return CacheCorruptedError(
        f"{path}: {problem}; cancellare il file per ricalcolare le predizioni"
    )


def _is_int(value: object) -> bool:
    return type(value) is int


def _parse_spans(path: Path, raw: object) -> list[ScoredSpan]:
    """Converte la lista di span di una frase, controllando i tipi."""
    if not isinstance(raw, list):
        raise _fail(path, "span di una frase non è una lista")
    spans: list[ScoredSpan] = []
    for item in raw:
        if not (isinstance(item, list) and len(item) == 4):
            raise _fail(path, f"span malformato: {item!r}")
        start, end, label, score = item
        if not (
            _is_int(start)
            and _is_int(end)
            and isinstance(label, str)
            and type(score) is float
            and math.isfinite(score)
        ):
            raise _fail(path, f"span con tipi errati: {item!r}")
        spans.append(ScoredSpan(start, end, label, score))
    return spans


def _read_entry(path: Path, key: str, sentences: Sequence[Sentence]) -> "Predictions":
    """Legge e valida un file di cache.

    Raises:
        CacheCorruptedError: Testo non decodificabile, JSON non valido, campi
            mancanti o di tipo sbagliato, ``key`` o ``format_version`` diversi
            dall'atteso, indici diversi (anche nell'ordine) da quelli delle frasi.
        OSError: Il file non si riesce a leggere (permessi, lock): non è un
            file corrotto e si propaga invariato.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _fail(
            path, f"contenuto non valido ({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(data, dict):
        raise _fail(path, "la radice non è un oggetto")
    missing = [
        f
        for f in ("format_version", "key", "components", "predictions")
        if f not in data
    ]
    if missing:
        raise _fail(path, f"campi mancanti: {missing}")
    if data["format_version"] != config.CACHE_FORMAT_VERSION or not _is_int(
        data["format_version"]
    ):
        raise _fail(path, f"format_version {data['format_version']!r} non atteso")
    if data["key"] != key:
        raise _fail(path, f"key interna {data['key']!r}, attesa {key!r}")
    if not isinstance(data["components"], dict):
        raise _fail(path, "components non è un oggetto")
    entries = data["predictions"]
    if not isinstance(entries, list):
        raise _fail(path, "predictions non è una lista")
    result: Predictions = {}
    indices: list[int] = []
    for entry in entries:
        if not (isinstance(entry, list) and len(entry) == 2 and _is_int(entry[0])):
            raise _fail(path, f"voce di predictions malformata: {entry!r}")
        indices.append(entry[0])
        result[entry[0]] = _parse_spans(path, entry[1])
    expected = [s.index for s in sentences]
    if indices != expected:
        raise _fail(path, "indici diversi da quelli delle frasi richieste")
    return result


def _serialize(
    key: str,
    components: Mapping[str, Any],
    predictions: "Predictions",
    order: list[int],
) -> str:
    """Testo del file di cache: deterministico, con le predizioni nell'ordine dato."""
    body = {
        "format_version": config.CACHE_FORMAT_VERSION,
        "key": key,
        "components": components,
        "predictions": [
            [index, [[s.start, s.end, s.label, s.score] for s in predictions[index]]]
            for index in order
        ],
    }
    return json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def predict_cached(
    sentences: Sequence[Sentence],
    label_prompts: Mapping[str, str],
    model_spec: "ModelSpec",
    *,
    threshold: float = config.BASE_THRESHOLD,
    batch_size: int = config.PREDICTION_BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    use_cache: bool = config.USE_CACHE,
    cache_dir: Path = config.CACHE_DIR,
) -> "Predictions":
    """``predict_parallel`` con memoizzazione su disco.

    Con ``use_cache`` False non legge né scrive nulla. Con un hit restituisce le
    predizioni del file senza avviare il pool. Con un miss predice, poi scrive il
    file in modo atomico (``cache_dir`` viene creata se manca). Si scrive solo su
    miss, quando il file finale non esiste: il ``PermissionError`` di
    ``os.replace`` con destinazione aperta su Windows non si gestisce.

    Args:
        sentences: Frasi da predire (mai quelle del test).
        label_prompts: Dizionario codice → prompt.
        model_spec: Modello da caricare nei worker.
        threshold: Soglia di predizione (default ``config.BASE_THRESHOLD``).
        batch_size: Frasi per batch.
        num_workers: Worker del motore; non entra nella chiave.
        use_cache: False per saltare la cache.
        cache_dir: Cartella dei file di cache.

    Returns:
        Mappa ``Sentence.index`` → span, nell'ordine di ``sentences``.

    Raises:
        CacheCorruptedError: Il file di cache esiste ma ha contenuto non valido
            o incoerente; non viene né ricalcolato né sovrascritto.
        OSError: Il file esiste ma non si riesce a leggere; si propaga invariato.
    """
    from src import multiprocess_engine

    def compute() -> "Predictions":
        return multiprocess_engine.predict_parallel(
            sentences,
            label_prompts,
            model_spec,
            threshold=threshold,
            batch_size=batch_size,
            num_workers=num_workers,
        )

    if not use_cache:
        return compute()
    components = cache_key_components(
        sentences, label_prompts, model_spec, threshold=threshold, batch_size=batch_size
    )
    key = cache_key(components)
    path = cache_dir / f"{key}.json"
    if path.exists():
        return _read_entry(path, key, sentences)
    predictions = compute()
    cache_dir.mkdir(parents=True, exist_ok=True)
    order = [s.index for s in sentences]
    atomic_write_text(path, _serialize(key, components, predictions, order) + "\n")
    return predictions
