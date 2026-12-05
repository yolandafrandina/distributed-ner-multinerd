"""Wrapper di GLiNER: caricamento, predizione su parole già divise, baseline.

La predizione usa la via interna di gliner che accetta testo già diviso in
parole (``prepare_base_input`` → ``collate_batch`` → ``_process_batches``,
gliner 0.2.30): ``predict_entities`` divide la stringa con il proprio splitter e
gli indici di parola non sarebbero più quelli di MultiNERD. ``label_names`` =
codici MultiNERD, quindi l'output esce già in codici. Nessuno stato globale: il
modello lo tiene chi chiama (un worker lo carica una volta per processo).

La ricerca della baseline si lancia con ``uv run python -m src.model_wrapper``;
la stessa ricerca sul modello fine-tuned (solo dizionario simple/en) con
``--model finetuned --weights-dir <cartella>``.
"""

import argparse
import csv
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from gliner import GLiNER
from huggingface_hub import scan_cache_dir, snapshot_download
from transformers import AutoConfig, AutoTokenizer

from src import config
from src.data_ingestion import (
    Sentence,
    Span,
    build_subsets,
    download_split_files,
    load_splits,
)
from src.evaluator import AlignmentError, EvaluationResult, evaluate, save_report

_ENCODER_COMPONENT = "text_encoder"
_SEARCH_COLUMNS = (
    "style",
    "language",
    "threshold",
    "precision",
    "recall",
    "f1",
    "n_pred_entities",
)
_BASELINE_SPLIT = "validation"


class LabelPromptError(ValueError):
    """Dizionario codice → prompt non valido (chiavi, prompt vuoti o uguali)."""


class TokenizerRevisionError(LookupError):
    """Revisione del tokenizer non ricavabile dalla cache di Hugging Face."""


class ScoredSpan(NamedTuple):
    """Entità predetta con il suo score: indici di parola, ``end`` inclusivo."""

    start: int
    end: int
    label: str
    score: float


class SearchRow(NamedTuple):
    """Riga della ricerca: metriche micro di uno stile × lingua × soglia."""

    style: str
    language: str
    threshold: float
    precision: float
    recall: float
    f1: float
    n_pred_entities: int


def load_model(
    model_id: str = config.MODEL_ID,
    revision: str = config.MODEL_REVISION,
    *,
    local_files_only: bool = False,
) -> GLiNER:
    """Carica il checkpoint alla revisione data, con encoder congelato e in eval.

    Il congelamento è quello nativo di gliner (``freeze_component``). La
    revisione vale per i pesi: il tokenizer dell'encoder non la riceve, vedi
    ``tokenizer_revision``.

    Args:
        model_id: Identificativo del checkpoint su Hugging Face.
        revision: Commit del checkpoint.
        local_files_only: Se True non usa la rete (checkpoint già in cache).

    Returns:
        Il modello, con il solo encoder di testo congelato.
    """
    model = GLiNER.from_pretrained(
        model_id, revision=revision, local_files_only=local_files_only
    )
    model.freeze_component(_ENCODER_COMPONENT)
    model.eval()
    return model


def ensure_model_files(
    model_id: str = config.MODEL_ID,
    revision: str = config.MODEL_REVISION,
    encoder_name: str = config.ENCODER_NAME,
) -> None:
    """Scarica nella cache di Hugging Face i file che i worker leggono offline.

    I worker caricano con ``local_files_only=True``: questa funzione, nel
    processo principale, porta in cache gli stessi file che ``load_model``
    scarica senza caricare il modello in RAM. Usa le stesse chiamate di gliner
    0.2.30: ``snapshot_download`` con repository e revisione (come
    ``_download_model``, model.py:1546-1559), ``AutoTokenizer.from_pretrained``
    sull'encoder (come ``_load_tokenizer``, model.py:1406-1411, perché lo
    snapshot non ha ``tokenizer_config.json``) e ``AutoConfig.from_pretrained``
    sull'encoder (come encoder.py:90-93). Con la cache piena e
    ``HF_HUB_OFFLINE=1`` non usa la rete.

    Args:
        model_id: Repository del checkpoint GLiNER.
        revision: Commit del checkpoint.
        encoder_name: Repository dell'encoder (tokenizer e configurazione).
    """
    snapshot_download(repo_id=model_id, revision=revision)
    AutoTokenizer.from_pretrained(encoder_name)
    AutoConfig.from_pretrained(encoder_name)


def tokenizer_revision(repo_id: str = config.ENCODER_NAME) -> str:
    """Revisione del tokenizer dell'encoder, letta dalla cache di Hugging Face.

    gliner carica il tokenizer da ``repo_id`` senza revisione, quindi usa ciò
    che la cache punta con il ref "main": è quel commit che si registra.

    Args:
        repo_id: Repository dell'encoder.

    Returns:
        L'hash del commit a cui punta "main" nella cache.

    Raises:
        TokenizerRevisionError: Se il repository non è in cache o "main" non
            punta a nessuna revisione.
    """
    for repo in scan_cache_dir().repos:
        if repo.repo_type == "model" and repo.repo_id == repo_id:
            for revision in repo.revisions:
                if "main" in revision.refs:
                    return revision.commit_hash
    raise TokenizerRevisionError(f"{repo_id}: nessuna revisione 'main' in cache")


def validate_label_prompts(prompts: Mapping[str, str]) -> None:
    """Verifica un dizionario codice → prompt.

    Le chiavi devono essere esattamente ``config.ENTITY_CLASSES``, i prompt non
    vuoti (spazi esclusi) e tutti diversi: con due prompt uguali la via interna
    di gliner perderebbe un'etichetta senza errori.

    Args:
        prompts: Dizionario codice MultiNERD → prompt.

    Raises:
        LabelPromptError: Chiavi mancanti o in più, prompt vuoti o duplicati.
    """
    missing = [c for c in config.ENTITY_CLASSES if c not in prompts]
    extra = sorted(set(prompts) - set(config.ENTITY_CLASSES))
    if missing or extra:
        raise LabelPromptError(f"chiavi non valide: mancanti {missing}, in più {extra}")
    empty = [code for code, prompt in prompts.items() if not prompt.strip()]
    if empty:
        raise LabelPromptError(f"prompt vuoti per {empty}")
    counts = Counter(prompts.values())
    duplicated = sorted(prompt for prompt, n in counts.items() if n > 1)
    if duplicated:
        raise LabelPromptError(f"prompt duplicati: {duplicated}")


def predict_scored(
    model: GLiNER,
    sentences: Sequence[Sentence],
    label_prompts: Mapping[str, str],
    *,
    threshold: float,
    batch_size: int = config.PREDICTION_BATCH_SIZE,
    flat_ner: bool = config.FLAT_NER,
) -> dict[int, list[ScoredSpan]]:
    """Predice gli span di ogni frase sulle sue parole, con lo score.

    Chiama ``model.eval()`` a ogni chiamata: la via interna di gliner non lo
    fa, e con il modello in train il dropout renderebbe le predizioni casuali.
    Gli span sono quelli con score > ``threshold`` dopo ``greedy_search``;
    ``multi_label`` è ``config.MULTI_LABEL``. È una funzione di modulo, senza
    stato, chiamabile da un worker.

    Args:
        model: Modello caricato con ``load_model``.
        sentences: Frasi da predire.
        label_prompts: Dizionario codice → prompt (vedi ``validate_label_prompts``).
        threshold: Soglia di gliner (confronto stretto).
        batch_size: Frasi per batch; gli score variano di circa 1e-5 col batch.
        flat_ner: True per vietare span sovrapposti.

    Returns:
        Mappa ``Sentence.index`` → span, con etichette in codici MultiNERD.

    Raises:
        LabelPromptError: Dizionario non valido.
        AlignmentError: Indici duplicati tra le frasi.
        ValueError: ``batch_size`` minore di 1.
    """
    validate_label_prompts(label_prompts)
    if batch_size < 1:
        raise ValueError(f"batch_size deve essere almeno 1, non {batch_size}")
    counts = Counter(s.index for s in sentences)
    duplicates = sorted(i for i, n in counts.items() if n > 1)
    if duplicates:
        raise AlignmentError(f"indici duplicati tra le frasi: {duplicates}")
    model.eval()
    codes = list(label_prompts)
    prompts = [label_prompts[code] for code in codes]
    input_x = model.prepare_base_input([list(s.tokens) for s in sentences])
    collator = model.create_collator()
    batches = (
        model.collate_batch(input_x[i : i + batch_size], prompts, collator, codes)
        for i in range(0, len(input_x), batch_size)
    )
    outputs = model._process_batches(batches, threshold, flat_ner, config.MULTI_LABEL)
    return {
        sentence.index: [
            ScoredSpan(span.start, span.end, span.entity_type, span.score)
            for span in spans
        ]
        for sentence, spans in zip(sentences, outputs, strict=True)
    }


def filter_by_threshold(
    scored: Mapping[int, Sequence[ScoredSpan]], threshold: float
) -> dict[int, list[Span]]:
    """Tiene gli span con score > ``threshold`` (stretto) e li converte in Span.

    Gli score di gliner sono float32 e il suo confronto ``probs > threshold``
    avviene in float32, quindi la soglia vale ``float32(threshold)``: uno score
    uguale a quel valore è escluso, come in gliner (in double sarebbe incluso,
    perché ad esempio float32(0,55) è maggiore di 0,55). Con ``flat_ner`` fisso
    e a parità di batch equivale a predire direttamente a ``threshold``: la
    soglia è applicata prima di ``greedy_search`` e uno span è scartato solo da
    uno con score maggiore.

    Args:
        scored: Output di ``predict_scored``.
        threshold: Soglia: uno score uguale (in float32) è escluso.

    Returns:
        Mappa ``Sentence.index`` → ``data_ingestion.Span``, pronta per evaluate.
    """
    limit = float(np.float32(threshold))
    return {
        index: [Span(s.start, s.end, s.label) for s in spans if s.score > limit]
        for index, spans in scored.items()
    }


def build_report_extra(
    *,
    label_style: str,
    language: str,
    threshold: float,
    tokenizer_rev: str,
    weights_dir: Path | None = None,
) -> dict[str, str | int | float]:
    """Metadati dei report di valutazione (chiave ``extra`` di ``save_report``).

    Unica costruzione, usata dalla ricerca di soglia (F6) e dalla valutazione
    finale (F8). Non contiene né numero di worker né uso della cache: il risultato
    non ne dipende e i JSON devono restare identici byte per byte.

    Args:
        label_style: Stile del dizionario di etichette.
        language: Lingua del dizionario.
        threshold: Soglia applicata.
        tokenizer_rev: Revisione del tokenizer (``tokenizer_revision()``).
        weights_dir: Cartella dei pesi per il fine-tuned, None per la baseline.

    Returns:
        I metadati; per il fine-tuned anche ``weights_sha256`` e ``profile``.
    """
    extra: dict[str, str | int | float] = {
        "model_id": config.MODEL_ID,
        "model_revision": config.MODEL_REVISION,
        "tokenizer_revision": tokenizer_rev,
        "label_style": label_style,
        "language": language,
        "threshold": threshold,
        "flat_ner": "true" if config.FLAT_NER else "false",
        "batch_size": config.PREDICTION_BATCH_SIZE,
    }
    if weights_dir is not None:
        # Import locale: src.trainer importa load_model da questo modulo.
        from src.trainer import read_training_metadata, sha256_file

        extra["weights_sha256"] = sha256_file(
            weights_dir / config.TRAINABLE_WEIGHTS_FILE
        )
        extra["profile"] = read_training_metadata(weights_dir)["profile"]
    return extra


def select_best(rows: Sequence[SearchRow]) -> SearchRow:
    """Sceglie la riga con la micro F1 massima (valori non arrotondati).

    Spareggio, in quest'ordine: |t − 0,5| minore, t maggiore, stile come in
    ``config.LABEL_STYLES``, lingua come in ``config.LABEL_LANGUAGES``. Le
    distanze si calcolano con Decimal: in float |0,45 − 0,5| e |0,55 − 0,5|
    sarebbero diversi e lo spareggio sulla t maggiore non scatterebbe mai.

    Args:
        rows: Righe della ricerca (almeno una).

    Returns:
        La riga scelta.
    """

    def order(row: SearchRow) -> tuple[float, Decimal, Decimal, int, int]:
        t = Decimal(repr(row.threshold))
        return (
            -row.f1,
            abs(t - Decimal("0.5")),
            -t,
            config.LABEL_STYLES.index(row.style),
            config.LABEL_LANGUAGES.index(row.language),
        )

    return min(rows, key=order)


def search_combination(
    model: GLiNER,
    sentences: Sequence[Sentence],
    style: str,
    language: str,
    *,
    thresholds: Sequence[float] = config.THRESHOLD_GRID,
    batch_size: int = config.PREDICTION_BATCH_SIZE,
    flat_ner: bool = config.FLAT_NER,
) -> tuple[list[SearchRow], dict[float, EvaluationResult], float]:
    """Valuta un dizionario su tutte le soglie con una sola predizione.

    Si predice alla soglia minima e si filtra con score > t per ciascuna t.

    Args:
        model: Modello caricato con ``load_model``.
        sentences: Frasi con gli span gold (il validation).
        style: Stile del dizionario in ``config.LABEL_PROMPTS``.
        language: Lingua del dizionario.
        thresholds: Soglie da valutare.
        batch_size: Frasi per batch.
        flat_ner: True per vietare span sovrapposti.

    Returns:
        Le righe (una per soglia, nell'ordine dato), i risultati di
        ``evaluate`` per soglia e i secondi della predizione.
    """
    start = time.perf_counter()
    scored = predict_scored(
        model,
        sentences,
        config.LABEL_PROMPTS[style][language],
        threshold=min(thresholds),
        batch_size=batch_size,
        flat_ner=flat_ner,
    )
    seconds = time.perf_counter() - start
    rows: list[SearchRow] = []
    results: dict[float, EvaluationResult] = {}
    for threshold in thresholds:
        result = evaluate(sentences, filter_by_threshold(scored, threshold))
        results[threshold] = result
        rows.append(
            SearchRow(
                style,
                language,
                threshold,
                result.micro.precision,
                result.micro.recall,
                result.micro.f1,
                result.n_pred_entities,
            )
        )
    return rows, results, seconds


def write_threshold_search(
    rows: Sequence[SearchRow],
    split: str = _BASELINE_SPLIT,
    reports_dir: Path = config.REPORTS_DIR,
    model: str = config.BASELINE_NAME,
) -> Path:
    """Scrive il CSV della ricerca, nell'ordine delle righe, senza timestamp.

    Args:
        rows: Righe da scrivere.
        split: Split valutato, usato nel nome del file.
        reports_dir: Cartella di destinazione (creata se manca).
        model: Nome del modello, usato nel nome del file.

    Returns:
        Il percorso del CSV scritto.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / config.THRESHOLD_SEARCH_FILE_TEMPLATE.format(
        model=model, split=split
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(_SEARCH_COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    row.style,
                    row.language,
                    f"{row.threshold:.2f}",
                    f"{row.precision:.4f}",
                    f"{row.recall:.4f}",
                    f"{row.f1:.4f}",
                    row.n_pred_entities,
                ]
            )
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Ricerca di soglia sul validation, per la baseline o per il fine-tuned.

    La baseline cerca su stile × lingua × soglia; il fine-tuned usa solo il
    dizionario ``config.LABEL_STYLE``/``config.LABEL_LANGUAGE`` (quello con cui
    è stato addestrato), con la stessa griglia e lo stesso spareggio.

    Args:
        argv: Argomenti da riga di comando (None = ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--model",
        choices=config.MODEL_NAMES,
        default=config.BASELINE_NAME,
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=config.TRAIN_PROFILES["full"].output_dir
    )
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args(argv)
    finetuned = args.model == config.FINETUNED_NAME
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    # Il test split non si carica.
    files = download_split_files()
    splits = load_splits({_BASELINE_SPLIT: files[_BASELINE_SPLIT]})
    validation = build_subsets(splits, names=(_BASELINE_SPLIT,))[_BASELINE_SPLIT]
    if finetuned:
        # Import locale: src.trainer importa load_model da questo modulo.
        from src.trainer import load_finetuned

        model = load_finetuned(args.weights_dir)
        combos = [(config.LABEL_STYLE, config.LABEL_LANGUAGE)]
    else:
        model = load_model()
        combos = [
            (s, lang) for s in config.LABEL_STYLES for lang in config.LABEL_LANGUAGES
        ]
    tok_revision = tokenizer_revision()
    print(f"thread torch: {torch.get_num_threads()} | frasi: {len(validation)}")
    rows: list[SearchRow] = []
    results: dict[tuple[str, str, float], EvaluationResult] = {}
    for style, language in combos:
        combo, by_threshold, seconds = search_combination(
            model, validation, style, language
        )
        rows.extend(combo)
        for threshold, result in by_threshold.items():
            results[(style, language, threshold)] = result
        top = select_best(combo)
        print(
            f"{style}/{language}: predizione {seconds:.1f}s | migliore "
            f"t={top.threshold:.2f} P={top.precision:.4f} "
            f"R={top.recall:.4f} F1={top.f1:.4f}"
        )
    best = select_best(rows)
    metrics = save_report(
        results[(best.style, best.language, best.threshold)],
        model=args.model,
        extra=build_report_extra(
            label_style=best.style,
            language=best.language,
            threshold=best.threshold,
            tokenizer_rev=tok_revision,
            weights_dir=args.weights_dir if finetuned else None,
        ),
        reports_dir=args.reports_dir,
    )
    search = write_threshold_search(
        rows, reports_dir=args.reports_dir, model=args.model
    )
    print(
        f"scelta: stile={best.style} lingua={best.language} "
        f"soglia={best.threshold} F1={best.f1:.4f}"
    )
    print(f"scritti: {metrics}\n         {search}")


if __name__ == "__main__":
    main()
