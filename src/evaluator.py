"""Valutazione strict IOB2 con seqeval e report di confronto.

Gold e predizioni passano dalla stessa funzione (``spans_to_tags``), che valida
gli span: nessuna correzione silenziosa, perché una predizione "riparata" in
silenzio gonfierebbe le metriche. Il modulo non importa torch né gliner.
"""

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from src import config
from src.data_ingestion import Sentence, Span

SEQEVAL_MODE = "strict"
_AVERAGES = ("micro avg", "macro avg", "weighted avg")
_COMPARISON_COLUMNS = (
    "row",
    "precision_baseline",
    "recall_baseline",
    "f1_baseline",
    "precision_finetuned",
    "recall_finetuned",
    "f1_finetuned",
    "delta_f1",
    "support",
)


class InvalidSpanError(ValueError):
    """Span non valido (confini, etichetta o sovrapposizione)."""


class AlignmentError(ValueError):
    """Predizioni non allineate alle frasi."""


class EmptyGroundTruthError(ValueError):
    """Il ground truth non contiene entità: la macro sarebbe NaN."""


class IncompatibleReportsError(ValueError):
    """I due report non si riferiscono agli stessi dati o ai modelli attesi."""


class UnknownModelError(ValueError):
    """Il nome del modello non è in ``config.MODEL_NAMES``."""


class MalformedReportError(ValueError):
    """Un JSON di report non ha la struttura scritta da ``save_report``."""


@dataclass(frozen=True)
class Metrics:
    """Precisione, recall e F1 con il numero di entità gold (support)."""

    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class EvaluationResult:
    """Risultato di una valutazione.

    ``per_class`` contiene solo le classi restituite da seqeval (gold ∪ pred),
    nell'ordine di ``config.ENTITY_CLASSES``. ``macro_classes`` sono le classi su
    cui è calcolata la macro, in ordine alfabetico come in seqeval.
    """

    split: str
    n_sentences: int
    n_gold_entities: int
    n_pred_entities: int
    micro: Metrics
    macro: Metrics
    per_class: dict[str, Metrics]
    macro_classes: tuple[str, ...]


def spans_to_tags(spans: Sequence[Span], n_tokens: int) -> list[str]:
    """Converte span in tag IOB2, validandoli.

    Si usa la stessa funzione per gold e predizioni, così le due parti sono
    confrontate con la stessa convenzione. Entità adiacenti dello stesso tipo
    danno ``B-X B-X``.

    Args:
        spans: Span con indici di parola, ``end`` inclusivo.
        n_tokens: Numero di token della frase.

    Returns:
        Un tag per token ("B-PER", "I-PER", "O", ...).

    Raises:
        InvalidSpanError: Se ``start`` < 0, ``start`` > ``end``, ``end`` >=
            ``n_tokens``, l'etichetta non è in ``config.ENTITY_CLASSES`` (anche
            "BIO" o in minuscolo) o due span si sovrappongono (duplicati inclusi).
    """
    for span in spans:
        if span.start < 0:
            raise InvalidSpanError(f"{span}: start negativo")
        if span.start > span.end:
            raise InvalidSpanError(f"{span}: start maggiore di end")
        if span.end >= n_tokens:
            raise InvalidSpanError(f"{span}: end fuori dai {n_tokens} token")
        if span.label not in config.ENTITY_CLASSES:
            raise InvalidSpanError(f"{span}: etichetta fuori da ENTITY_CLASSES")
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if cur.start <= prev.end:
            raise InvalidSpanError(f"span sovrapposti: {prev} e {cur}")
    tags = ["O"] * n_tokens
    for span in spans:
        tags[span.start] = f"B-{span.label}"
        for pos in range(span.start + 1, span.end + 1):
            tags[pos] = f"I-{span.label}"
    return tags


def _check_alignment(
    sentences: Sequence[Sentence], predictions: Mapping[int, Sequence[Span]]
) -> None:
    """Verifica che le chiavi delle predizioni coincidano con le frasi."""
    splits = sorted({s.split for s in sentences})
    if len(splits) > 1:
        raise AlignmentError(f"frasi di split diversi: {splits}")
    counts = Counter(s.index for s in sentences)
    duplicates = sorted(i for i, n in counts.items() if n > 1)
    if duplicates:
        raise AlignmentError(f"indici duplicati tra le frasi: {duplicates}")
    missing = sorted(set(counts) - set(predictions))
    extra = sorted(set(predictions) - set(counts))
    if missing or extra:
        raise AlignmentError(
            f"chiavi delle predizioni non allineate: mancanti {missing}, in più {extra}"
        )


def _tags(sentence: Sentence, spans: Sequence[Span], kind: str) -> list[str]:
    """Converte gli span di una frase indicando split e indice negli errori."""
    try:
        return spans_to_tags(spans, len(sentence.tokens))
    except InvalidSpanError as exc:
        raise InvalidSpanError(
            f"{sentence.split}[{sentence.index}] ({kind}): {exc}"
        ) from exc


def _metrics(row: Mapping[str, float | int]) -> Metrics:
    """Righe di seqeval (numpy) → ``Metrics`` con tipi Python."""
    return Metrics(
        float(row["precision"]),
        float(row["recall"]),
        float(row["f1-score"]),
        int(row["support"]),
    )


def evaluate(
    sentences: Sequence[Sentence], predictions: Mapping[int, Sequence[Span]]
) -> EvaluationResult:
    """Calcola P/R/F1 micro, macro e per classe con seqeval strict IOB2.

    Con ``zero_division=0`` (``config.EVAL_ZERO_DIVISION``) i valori sono
    identici a quelli di "warn", che però emette ``UndefinedMetricWarning``;
    con 1 le medie risulterebbero gonfiate. La macro è quella nativa di seqeval,
    sulle classi di gold ∪ pred. Si usa ``classification_report`` e non i
    ``*_score``, che senza ``scheme`` ricadono sul conteggio non strict.

    Args:
        sentences: Frasi con gli span gold (tutte dello stesso split).
        predictions: Span predetti, con chiave ``Sentence.index``.

    Returns:
        Il risultato della valutazione.

    Raises:
        AlignmentError: Chiavi mancanti o in più, indici duplicati o split
            diversi.
        InvalidSpanError: Span non valido, in gold o nelle predizioni.
        EmptyGroundTruthError: Il gold non ha entità (la macro sarebbe NaN).
    """
    _check_alignment(sentences, predictions)
    y_true = [_tags(s, s.spans, "gold") for s in sentences]
    y_pred = [_tags(s, predictions[s.index], "predizioni") for s in sentences]
    n_gold = sum(len(s.spans) for s in sentences)
    n_pred = sum(len(predictions[s.index]) for s in sentences)
    if n_gold == 0:
        raise EmptyGroundTruthError("il ground truth non contiene entità")
    report = classification_report(
        y_true,
        y_pred,
        mode=SEQEVAL_MODE,
        scheme=IOB2,
        zero_division=config.EVAL_ZERO_DIVISION,
        output_dict=True,
    )
    per_class = {
        cls: _metrics(report[cls]) for cls in config.ENTITY_CLASSES if cls in report
    }
    return EvaluationResult(
        split=sentences[0].split,
        n_sentences=len(sentences),
        n_gold_entities=n_gold,
        n_pred_entities=n_pred,
        micro=_metrics(report["micro avg"]),
        macro=_metrics(report["macro avg"]),
        per_class=per_class,
        macro_classes=tuple(sorted(per_class)),
    )


def _metrics_dict(metrics: Metrics) -> dict[str, float | int]:
    return {
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "support": metrics.support,
    }


def save_report(
    result: EvaluationResult,
    *,
    model: str,
    extra: Mapping[str, str | int | float],
    reports_dir: Path = config.REPORTS_DIR,
) -> Path:
    """Scrive il JSON di una valutazione.

    Niente timestamp: con lo stesso input si ottengono gli stessi byte. I
    metadati di chi chiama (seed, dimensioni, ...) vanno in ``extra``.

    Args:
        result: Risultato di ``evaluate``.
        model: Nome del modello, usato nel nome del file.
        extra: Metadati liberi, scritti sotto la chiave "extra".
        reports_dir: Cartella di destinazione (creata se manca).

    Returns:
        Il percorso del file scritto.

    Raises:
        UnknownModelError: ``model`` non è in ``config.MODEL_NAMES``.
        ValueError: Se un valore non è finito (``allow_nan=False``).
    """
    if model not in config.MODEL_NAMES:
        raise UnknownModelError(
            f"modello {model!r} sconosciuto: ammessi {config.MODEL_NAMES}"
        )
    data = {
        "model": model,
        "split": result.split,
        "n_sentences": result.n_sentences,
        "n_gold_entities": result.n_gold_entities,
        "n_pred_entities": result.n_pred_entities,
        "seqeval_version": version("seqeval"),
        "mode": SEQEVAL_MODE,
        "scheme": IOB2.__name__,
        "zero_division": config.EVAL_ZERO_DIVISION,
        "macro_classes": list(result.macro_classes),
        "micro": _metrics_dict(result.micro),
        "macro": _metrics_dict(result.macro),
        "per_class": {c: _metrics_dict(m) for c, m in result.per_class.items()},
        "extra": dict(extra),
    }
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / config.METRICS_FILE_TEMPLATE.format(
        model=model, split=result.split
    )
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


_METRIC_KEYS = ("precision", "recall", "f1", "support")
_REPORT_KEYS = (
    "model",
    "split",
    "n_sentences",
    "n_gold_entities",
    "micro",
    "macro",
    "per_class",
)


def _load(path: Path) -> dict:
    """Legge un report e ne controlla la struttura.

    Raises:
        MalformedReportError: JSON non valido, chiave mancante o metriche
            incomplete; il messaggio indica file e chiave.
    """

    def fail(problem: str) -> MalformedReportError:
        return MalformedReportError(f"{path}: {problem}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise fail(f"JSON non valido ({exc})") from exc
    if not isinstance(data, dict):
        raise fail("la radice non è un oggetto")
    for key in _REPORT_KEYS:
        if key not in data:
            raise fail(f"chiave mancante: {key!r}")
    blocks = {"micro": data["micro"], "macro": data["macro"]}
    if not isinstance(data["per_class"], dict):
        raise fail("per_class non è un oggetto")
    blocks.update({f"per_class.{c}": m for c, m in data["per_class"].items()})
    for name, block in blocks.items():
        if not isinstance(block, dict):
            raise fail(f"{name} non è un oggetto")
        for key in _METRIC_KEYS:
            if key not in block:
                raise fail(f"chiave mancante: {name}.{key}")
    return data


def _check_compatible(baseline: Mapping, finetuned: Mapping) -> None:
    """Verifica che i due report siano dei modelli attesi e sugli stessi dati."""
    for role, report, expected in (
        ("primo", baseline, config.BASELINE_NAME),
        ("secondo", finetuned, config.FINETUNED_NAME),
    ):
        if report["model"] != expected:
            raise IncompatibleReportsError(
                f"il {role} report è di {report['model']!r}, atteso {expected!r}"
            )
    for key in ("split", "n_sentences", "n_gold_entities"):
        if baseline[key] != finetuned[key]:
            raise IncompatibleReportsError(
                f"{key} diverso: {baseline[key]!r} contro {finetuned[key]!r}"
            )
    for cls in baseline["per_class"].keys() & finetuned["per_class"].keys():
        a = baseline["per_class"][cls]["support"]
        b = finetuned["per_class"][cls]["support"]
        if a != b:
            raise IncompatibleReportsError(f"support di {cls} diverso: {a} contro {b}")


def _comparison_row(
    name: str, base: Mapping | None, fine: Mapping | None, support: int | None
) -> list[str]:
    """Riga del CSV: celle vuote dove manca un report, 4 decimali."""
    cells = [name]
    for side in (base, fine):
        if side is None:
            cells += [""] * 3
        else:
            cells += [f"{side[k]:.4f}" for k in ("precision", "recall", "f1")]
    if base is None or fine is None:
        cells.append("")
    else:
        cells.append(f"{fine['f1'] - base['f1']:.4f}")
    cells.append("" if support is None else str(support))
    return cells


def write_comparison(
    baseline_json: Path,
    finetuned_json: Path,
    reports_dir: Path = config.REPORTS_DIR,
) -> Path:
    """Scrive il CSV di confronto baseline vs fine-tuned leggendo i due JSON.

    Righe: micro, macro e le classi di ``config.ENTITY_CLASSES`` in ordine. Una
    classe assente da un JSON (né in gold né in pred) lascia le celle vuote;
    ``delta_f1`` è finetuned − baseline.

    Args:
        baseline_json: Report del modello baseline.
        finetuned_json: Report del modello fine-tuned.
        reports_dir: Cartella di destinazione (creata se manca).

    Returns:
        Il percorso del CSV scritto.

    Raises:
        MalformedReportError: Un JSON non ha la struttura di ``save_report``.
        IncompatibleReportsError: Il primo report non è del baseline o il
            secondo non è del fine-tuned, oppure differiscono per split,
            n_sentences, n_gold_entities o support di una classe comune.
    """
    base = _load(baseline_json)
    fine = _load(finetuned_json)
    _check_compatible(base, fine)
    n_gold = base["n_gold_entities"]
    rows = [
        _comparison_row("micro", base["micro"], fine["micro"], n_gold),
        _comparison_row("macro", base["macro"], fine["macro"], n_gold),
    ]
    for cls in config.ENTITY_CLASSES:
        b = base["per_class"].get(cls)
        f = fine["per_class"].get(cls)
        support = (b or f or {}).get("support")
        rows.append(_comparison_row(cls, b, f, support))
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / config.COMPARISON_FILE_TEMPLATE.format(split=base["split"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(_COMPARISON_COLUMNS)
        writer.writerows(rows)
    return path
