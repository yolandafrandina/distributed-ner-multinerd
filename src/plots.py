"""Grafici di F8.1: leggono solo i file di ``results/`` e scrivono tre PNG.

Nessuna metrica o tempo viene ricalcolato: ogni numero disegnato è una cella
di un CSV di ``results/`` (le mediane dai riepiloghi, il minimo e il massimo
dalle ripetizioni). Le funzioni ``plot_*`` costruiscono una ``Figure`` senza
passare da ``pyplot`` (nessuno stato globale, nessuna figura da chiudere).
Uso: ``uv run --group plots python -m src.plots``.
"""

import argparse
import csv
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src import benchmark, config

# Colonne del CSV di confronto (src/evaluator.py, _COMPARISON_COLUMNS).
_ROW = "row"
_F1_BASELINE = "f1_baseline"
_F1_FINETUNED = "f1_finetuned"
_SUPPORT = "support"
# Colonne delle misure, prese da src/benchmark.py per posizione.
_CONFIG = benchmark.SUMMARY_COLUMNS["speedup"][0]
_SUMMARY_TOTAL = benchmark.SUMMARY_COLUMNS["speedup"][1]
_SUMMARY_PREDICT = benchmark.SUMMARY_COLUMNS["speedup"][2]
_SUMMARY_THROUGHPUT = benchmark.SUMMARY_COLUMNS["batch"][2]
_RUNS_TOTAL = benchmark.RUN_COLUMNS["speedup"][-3]
_RUNS_PREDICT = benchmark.RUN_COLUMNS["speedup"][-2]
_RUNS_THROUGHPUT = benchmark.RUN_COLUMNS["batch"][-1]


class MalformedResultsError(ValueError):
    """Un file di ``results/`` non ha le righe, le colonne o i valori attesi."""


@dataclass(frozen=True)
class ClassF1:
    """F1 di una classe sul test, per baseline e fine-tuned, con il support."""

    name: str
    f1_baseline: float
    f1_finetuned: float
    support: int


@dataclass(frozen=True)
class Stat:
    """Mediana di una misura con il minimo e il massimo delle ripetizioni."""

    median: float
    low: float
    high: float


@dataclass(frozen=True)
class SpeedupPoint:
    """Tempi totale e di predizione di una configurazione."""

    config: str
    label: str
    total: Stat
    predict: Stat


@dataclass(frozen=True)
class BatchPoint:
    """Throughput (frasi al secondo) per una dimensione del batch."""

    batch_size: int
    throughput: Stat


Cells = dict[str, str | None]
Rows = list[tuple[int, Cells]]


def _read_csv(path: Path, columns: Sequence[str]) -> Rows:
    """Legge un CSV con ``csv.DictReader`` e controlla le colonne richieste.

    Args:
        path: File da leggere.
        columns: Colonne che devono esistere.

    Returns:
        Le righe di dati con il loro numero di riga nel file (l'intestazione è 1).

    Raises:
        MalformedResultsError: Manca una delle colonne.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        for column in columns:
            if column not in header:
                raise MalformedResultsError(f"{path}: colonna mancante: {column!r}")
        return [(index, dict(row)) for index, row in enumerate(reader, start=2)]


def _number(path: Path, line: int, row: Cells, column: str) -> float:
    """Legge una cella come numero finito.

    Raises:
        MalformedResultsError: Cella vuota, non numerica o non finita.
    """
    raw = row.get(column)
    where = f"{path}, riga {line}, colonna {column!r}"
    if raw is None or raw == "":
        raise MalformedResultsError(f"{where}: cella vuota")
    try:
        value = float(raw)
    except ValueError as exc:
        raise MalformedResultsError(f"{where}: valore non numerico {raw!r}") from exc
    if not math.isfinite(value):
        raise MalformedResultsError(f"{where}: valore non finito {raw!r}")
    return value


def _find(path: Path, rows: Rows, key: str, value: str) -> tuple[int, Cells]:
    """Trova la riga con ``row[key] == value``.

    Raises:
        MalformedResultsError: La riga non c'è.
    """
    for line, row in rows:
        if row.get(key) == value:
            return line, row
    raise MalformedResultsError(f"{path}: riga mancante: {key}={value!r}")


def _runs_range(path: Path, rows: Rows, name: str, column: str) -> tuple[float, float]:
    """Minimo e massimo di ``column`` fra le ripetizioni della configurazione.

    Raises:
        MalformedResultsError: Le ripetizioni non sono ``BENCHMARK_REPETITIONS``
            o una cella non è un numero.
    """
    values = [
        _number(path, line, row, column) for line, row in rows if row[_CONFIG] == name
    ]
    if len(values) != config.BENCHMARK_REPETITIONS:
        raise MalformedResultsError(
            f"{path}: {name!r} ha {len(values)} ripetizioni, "
            f"attese {config.BENCHMARK_REPETITIONS}"
        )
    return min(values), max(values)


def _stat(
    paths: tuple[Path, Path],
    rows: tuple[Rows, Rows],
    name: str,
    columns: tuple[str, str],
) -> Stat:
    """Mediana dal riepilogo e minimo/massimo dalle esecuzioni di ``name``."""
    summary_path, runs_path = paths
    summary_rows, runs_rows = rows
    summary_column, runs_column = columns
    line, row = _find(summary_path, summary_rows, _CONFIG, name)
    median = _number(summary_path, line, row, summary_column)
    low, high = _runs_range(runs_path, runs_rows, name, runs_column)
    return Stat(median, low, high)


def _benchmark_files(results_dir: Path, name: str) -> tuple[Path, Path]:
    """Percorsi del riepilogo e delle esecuzioni di una misura."""
    return (
        results_dir / config.BENCHMARK_SUMMARY_FILE_TEMPLATE.format(name=name),
        results_dir / config.BENCHMARK_RUNS_FILE_TEMPLATE.format(name=name),
    )


def read_f1(results_dir: Path) -> list[ClassF1]:
    """F1 per classe dal CSV di confronto del test, nell'ordine di ENTITY_CLASSES.

    Args:
        results_dir: Cartella dei risultati.

    Returns:
        Una voce per ciascuna classe di ``config.ENTITY_CLASSES``.

    Raises:
        MalformedResultsError: Classe o colonna mancante, valore non valido o
            support non intero.
    """
    path = results_dir / config.COMPARISON_FILE_TEMPLATE.format(split="test")
    rows = _read_csv(path, (_ROW, _F1_BASELINE, _F1_FINETUNED, _SUPPORT))
    result: list[ClassF1] = []
    for name in config.ENTITY_CLASSES:
        line, row = _find(path, rows, _ROW, name)
        support = _number(path, line, row, _SUPPORT)
        if not support.is_integer():
            raise MalformedResultsError(
                f"{path}, riga {line}, colonna {_SUPPORT!r}: "
                f"support non intero {row[_SUPPORT]!r}"
            )
        result.append(
            ClassF1(
                name,
                _number(path, line, row, _F1_BASELINE),
                _number(path, line, row, _F1_FINETUNED),
                int(support),
            )
        )
    return result


def _speedup_label(workers: int | None) -> str:
    """Etichetta di una configurazione: N worker o il riferimento a un processo."""
    if workers is None:
        return f"1 processo × {config.BENCHMARK_REFERENCE_THREADS} thread"
    return f"{workers} worker"


def read_speedup(results_dir: Path) -> list[SpeedupPoint]:
    """Tempi totale e di predizione per 1/2/4 worker e per il riferimento.

    Args:
        results_dir: Cartella dei risultati.

    Returns:
        Le configurazioni di ``config.BENCHMARK_WORKERS`` e, per ultimo, il
        riferimento ``config.BENCHMARK_REFERENCE_THREADS``.

    Raises:
        MalformedResultsError: Configurazione, colonna o ripetizione mancante,
            oppure valore non valido.
    """
    summary_path, runs_path = _benchmark_files(results_dir, "speedup")
    summary = _read_csv(summary_path, (_CONFIG, _SUMMARY_TOTAL, _SUMMARY_PREDICT))
    runs = _read_csv(runs_path, (_CONFIG, _RUNS_TOTAL, _RUNS_PREDICT))
    entries: list[tuple[str, int | None]] = [
        (f"workers_{w}", w) for w in config.BENCHMARK_WORKERS
    ]
    entries.append((benchmark.reference_config(), None))
    paths = (summary_path, runs_path)
    return [
        SpeedupPoint(
            name,
            _speedup_label(workers),
            _stat(paths, (summary, runs), name, (_SUMMARY_TOTAL, _RUNS_TOTAL)),
            _stat(paths, (summary, runs), name, (_SUMMARY_PREDICT, _RUNS_PREDICT)),
        )
        for name, workers in entries
    ]


def read_batch(results_dir: Path) -> list[BatchPoint]:
    """Throughput (frasi al secondo) per ogni batch di ``BENCHMARK_BATCH_SIZES``.

    Args:
        results_dir: Cartella dei risultati.

    Returns:
        Una voce per dimensione del batch, nell'ordine di config.

    Raises:
        MalformedResultsError: Configurazione, colonna o ripetizione mancante,
            oppure valore non valido.
    """
    summary_path, runs_path = _benchmark_files(results_dir, "batch")
    summary = _read_csv(summary_path, (_CONFIG, _SUMMARY_THROUGHPUT))
    runs = _read_csv(runs_path, (_CONFIG, _RUNS_THROUGHPUT))
    return [
        BatchPoint(
            size,
            _stat(
                (summary_path, runs_path),
                (summary, runs),
                f"batch_{size}",
                (_SUMMARY_THROUGHPUT, _RUNS_THROUGHPUT),
            ),
        )
        for size in config.BENCHMARK_BATCH_SIZES
    ]


@contextmanager
def _style() -> Iterator[None]:
    """Stile comune dei grafici, valido solo dentro il blocco."""
    rc = {
        "font.family": config.PLOT_FONT_FAMILY,
        "font.size": config.PLOT_FONT_SIZE,
        "axes.titlesize": config.PLOT_TITLE_SIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with matplotlib.rc_context(rc):
        yield


def _it(value: float, decimals: int) -> str:
    """Numero con la virgola decimale italiana, arrotondato per eccesso a metà.

    Si arrotonda la forma decimale più corta del numero (3.175 → 3,18): il
    formato di Python lavorerebbe sul binario e darebbe 3,17.
    """
    rounded = Decimal(repr(float(value))).quantize(
        Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP
    )
    return f"{rounded:f}".replace(".", ",")


def _comma_formatter(decimals: int) -> FuncFormatter:
    """Formattatore degli assi con la virgola decimale."""
    return FuncFormatter(lambda value, _pos: _it(value, decimals))


def plot_f1(data: Sequence[ClassF1]) -> Figure:
    """Barre orizzontali affiancate: F1 per classe, baseline contro fine-tuned.

    Args:
        data: Una voce per classe; la prima sta in alto.

    Returns:
        La figura (non salvata).
    """
    height = 0.38
    with _style():
        fig = Figure(
            figsize=config.PLOT_F1_FIGSIZE, dpi=config.PLOT_DPI, layout="constrained"
        )
        ax = fig.subplots()
        rows = range(len(data))
        ax.barh(
            [r - height / 2 for r in rows],
            [c.f1_baseline for c in data],
            height,
            color=config.PLOT_COLOR_BASELINE,
            label="Baseline",
        )
        ax.barh(
            [r + height / 2 for r in rows],
            [c.f1_finetuned for c in data],
            height,
            color=config.PLOT_COLOR_FINETUNED,
            label="Fine-tuned",
        )
        ax.set_yticks(list(rows), [f"{c.name} (n={c.support})" for c in data])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(_comma_formatter(1))
        ax.set_xlabel("F1")
        ax.grid(axis="y", visible=False)
        ax.set_title("F1 per classe sul test: baseline vs fine-tuned")
        ax.legend(loc="lower right")
    return fig


def plot_speedup(data: Sequence[SpeedupPoint]) -> Figure:
    """Barre raggruppate: tempo totale e di predizione per configurazione.

    Args:
        data: Le configurazioni, nell'ordine in cui compaiono sull'asse x.

    Returns:
        La figura (non salvata), con baffi min–max e valore sopra ogni barra.
    """
    width = 0.38
    with _style():
        fig = Figure(
            figsize=config.PLOT_SPEEDUP_FIGSIZE,
            dpi=config.PLOT_DPI,
            layout="constrained",
        )
        ax = fig.subplots()
        series: tuple[tuple[str, str, list[Stat], float], ...] = (
            ("Totale", config.PLOT_COLOR_TOTAL, [p.total for p in data], -width / 2),
            (
                "Predizione",
                config.PLOT_COLOR_PREDICT,
                [p.predict for p in data],
                width / 2,
            ),
        )
        for label, color, stats, shift in series:
            xs = [i + shift for i in range(len(data))]
            ax.bar(
                xs,
                [s.median for s in stats],
                width,
                color=color,
                label=label,
                yerr=[
                    [s.median - s.low for s in stats],
                    [s.high - s.median for s in stats],
                ],
                error_kw={"ecolor": "#333333", "capsize": 3, "elinewidth": 1.0},
            )
            for x, s in zip(xs, stats, strict=True):
                ax.annotate(
                    _it(s.median, 1),
                    (x, s.high),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                )
        ax.set_xticks(range(len(data)), [p.label for p in data])
        ax.set_ylabel("Tempo (s)")
        ax.yaxis.set_major_formatter(_comma_formatter(0))
        top = max(p.total.high for p in data)
        ax.set_ylim(0, top * 1.12)
        ax.grid(axis="x", visible=False)
        ax.set_title(
            f"Tempi su {config.BENCHMARK_SENTENCES} frasi del validation "
            f"(mediana di {config.BENCHMARK_REPETITIONS})"
        )
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))
    return fig


def plot_throughput(data: Sequence[BatchPoint]) -> Figure:
    """Linea con marcatori: frasi al secondo per dimensione del batch.

    Args:
        data: Una voce per dimensione del batch, in ordine crescente.

    Returns:
        La figura (non salvata), con baffi min–max; il batch usato in
        ``config.PREDICTION_BATCH_SIZE`` è evidenziato.
    """
    with _style():
        fig = Figure(
            figsize=config.PLOT_THROUGHPUT_FIGSIZE,
            dpi=config.PLOT_DPI,
            layout="constrained",
        )
        ax = fig.subplots()
        xs = list(range(len(data)))
        medians = [p.throughput.median for p in data]
        ax.errorbar(
            xs,
            medians,
            yerr=[
                [p.throughput.median - p.throughput.low for p in data],
                [p.throughput.high - p.throughput.median for p in data],
            ],
            color=config.PLOT_COLOR_FINETUNED,
            marker="o",
            capsize=3,
            elinewidth=1.0,
        )
        for x, p in zip(xs, data, strict=True):
            ax.annotate(
                _it(p.throughput.median, 2),
                (x, p.throughput.high),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
        sizes = [p.batch_size for p in data]
        if config.PREDICTION_BATCH_SIZE in sizes:
            used = sizes.index(config.PREDICTION_BATCH_SIZE)
            ax.plot(
                [used],
                [medians[used]],
                marker="o",
                markersize=11,
                markerfacecolor="none",
                markeredgecolor=config.PLOT_COLOR_HIGHLIGHT,
                markeredgewidth=2.0,
                linestyle="none",
            )
            ax.annotate(
                "batch usato",
                (used, medians[used]),
                xytext=(0, -38),
                textcoords="offset points",
                ha="center",
                color=config.PLOT_COLOR_HIGHLIGHT,
                arrowprops={"arrowstyle": "->", "color": config.PLOT_COLOR_HIGHLIGHT},
            )
        ax.set_xticks(xs, [str(s) for s in sizes])
        ax.set_xlabel("Dimensione del batch")
        ax.set_ylabel("Frasi al secondo")
        ax.yaxis.set_major_formatter(_comma_formatter(1))
        ax.set_ylim(0, max(p.throughput.high for p in data) * 1.2)
        ax.grid(axis="x", visible=False)
        ax.set_title(
            "Throughput al variare del batch "
            f"({config.WORKER_NUM_THREADS} thread, "
            f"{config.BENCHMARK_BATCH_SENTENCES} frasi)"
        )
    return fig


def save_figure(fig: Figure, path: Path) -> None:
    """Salva una figura in PNG, senza data né percorsi nei metadati.

    Args:
        fig: Figura da salvare.
        path: File di destinazione (la cartella deve esistere).
    """
    with _style():
        fig.savefig(
            path, format="png", dpi=config.PLOT_DPI, metadata={"Software": None}
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Genera i tre grafici da ``results/`` in ``results/figures/``.

    Args:
        argv: Argomenti da riga di comando (None = ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.FIGURES_DIR)
    args = parser.parse_args(argv)
    jobs: tuple[tuple[str, Callable[[], Figure]], ...] = (
        (config.PLOT_F1_FILE, lambda: plot_f1(read_f1(args.results_dir))),
        (
            config.PLOT_SPEEDUP_FILE,
            lambda: plot_speedup(read_speedup(args.results_dir)),
        ),
        (
            config.PLOT_THROUGHPUT_FILE,
            lambda: plot_throughput(read_batch(args.results_dir)),
        ),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, build in jobs:
        path = args.out_dir / name
        save_figure(build(), path)
        print(path)


if __name__ == "__main__":
    main()
