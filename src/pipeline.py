"""Valutazione finale di baseline e fine-tuned sul test, con il motore e la cache.

``run_evaluation`` è l'unica funzione pubblica che carica il test split: le
soglie, lo stile e la lingua vengono solo da ``config``, quindi nessuna scelta
può dipendere dal test. Per ogni modello si predice una volta a
``config.BASE_THRESHOLD`` (con cache), si filtra con la soglia del modello, si
valuta e si scrive il JSON; poi si scrive il CSV di confronto. Numero di worker
e uso della cache non entrano nei report: con gli stessi dati i file sono
identici byte per byte.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

from src import config
from src.caching_manager import predict_cached
from src.data_ingestion import (
    Sentence,
    build_subsets,
    download_split_files,
    load_splits,
)
from src.evaluator import evaluate, save_report, write_comparison
from src.model_wrapper import (
    build_report_extra,
    ensure_model_files,
    filter_by_threshold,
    tokenizer_revision,
)
from src.multiprocess_engine import ModelSpec
from src.trainer import download_release_weights

logger = logging.getLogger(__name__)

_TEST_SPLIT = "test"


def _threshold(model_name: str) -> float:
    """Soglia di ``config`` per il modello (letta a ogni chiamata)."""
    if model_name == config.BASELINE_NAME:
        return config.BASELINE_THRESHOLD
    return config.FINETUNED_THRESHOLD


def _evaluate_sentences(
    sentences: Sequence[Sentence],
    *,
    num_workers: int,
    use_cache: bool,
    reports_dir: Path,
    cache_dir: Path,
    weights_dir: Path,
) -> tuple[Path, Path, Path]:
    """Valuta baseline e fine-tuned su una lista di frasi e scrive i report.

    Args:
        sentences: Frasi con gli span gold, di un solo split.
        num_workers: Worker del motore.
        use_cache: False per non leggere né scrivere la cache.
        reports_dir: Cartella dei report.
        cache_dir: Cartella della cache.
        weights_dir: Cartella dei pesi del fine-tuned.

    Returns:
        I percorsi di JSON baseline, JSON fine-tuned e CSV di confronto.
    """
    prompts = config.LABEL_PROMPTS[config.LABEL_STYLE][config.LABEL_LANGUAGE]
    tok_revision = tokenizer_revision()
    reports: list[Path] = []
    for name in config.MODEL_NAMES:
        finetuned = name == config.FINETUNED_NAME
        spec = ModelSpec(name, weights_dir if finetuned else None)
        threshold = _threshold(name)
        logger.info("%s: predizione di %d frasi", name, len(sentences))
        scored = predict_cached(
            sentences,
            prompts,
            spec,
            threshold=config.BASE_THRESHOLD,
            num_workers=num_workers,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        result = evaluate(sentences, filter_by_threshold(scored, threshold))
        extra = build_report_extra(
            label_style=config.LABEL_STYLE,
            language=config.LABEL_LANGUAGE,
            threshold=threshold,
            tokenizer_rev=tok_revision,
            weights_dir=weights_dir if finetuned else None,
        )
        reports.append(
            save_report(result, model=name, extra=extra, reports_dir=reports_dir)
        )
    baseline, finetuned_report = reports
    comparison = write_comparison(baseline, finetuned_report, reports_dir=reports_dir)
    return baseline, finetuned_report, comparison


def run_evaluation(
    num_workers: int = config.NUM_WORKERS,
    use_cache: bool = config.USE_CACHE,
    *,
    reports_dir: Path = config.REPORTS_DIR,
    cache_dir: Path = config.CACHE_DIR,
    weights_dir: Path = config.TRAIN_PROFILES["full"].output_dir,
) -> tuple[Path, Path, Path]:
    """Valuta baseline e fine-tuned sul test (1.000 frasi) e scrive i report.

    Se ``training_metadata.json`` manca in ``weights_dir`` si scaricano i pesi
    della Release (con verifica SHA-256) prima di caricare il fine-tuned.
    Checkpoint ed encoder si portano nella cache di Hugging Face prima di
    ``tokenizer_revision`` e dei worker, che caricano solo da cache.

    Args:
        num_workers: Worker del motore, tra 1 e ``config.MAX_WORKERS``.
        use_cache: False per non usare la cache delle predizioni.
        reports_dir: Cartella dei report (default ``config.REPORTS_DIR``).
        cache_dir: Cartella della cache (default ``config.CACHE_DIR``).
        weights_dir: Cartella dei pesi del fine-tuned.

    Returns:
        I percorsi di ``metrics_baseline_test.json``,
        ``metrics_finetuned_test.json`` e ``comparison_test.csv``.
    """
    if not (weights_dir / config.TRAINING_METADATA_FILE).exists():
        logger.info("pesi assenti in %s: download dalla Release", weights_dir)
        download_release_weights(weights_dir)
    ensure_model_files()
    files = download_split_files()
    splits = load_splits({_TEST_SPLIT: files[_TEST_SPLIT]})
    test = build_subsets(splits, names=(_TEST_SPLIT,))[_TEST_SPLIT]
    return _evaluate_sentences(
        test,
        num_workers=num_workers,
        use_cache=use_cache,
        reports_dir=reports_dir,
        cache_dir=cache_dir,
        weights_dir=weights_dir,
    )
