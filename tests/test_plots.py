"""Test di src/plots.py sui file veri di results/ e su CSV modificati."""

import re
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from src import config, plots

RESULTS = config.RESULTS_DIR
PNG_NAMES = {
    config.PLOT_F1_FILE,
    config.PLOT_SPEEDUP_FILE,
    config.PLOT_THROUGHPUT_FILE,
}


def test_read_f1_on_real_files() -> None:
    """Valori noti del CSV di confronto, nell'ordine di ENTITY_CLASSES."""
    data = {c.name: c for c in plots.read_f1(RESULTS)}
    assert list(data) == list(config.ENTITY_CLASSES)
    assert (data["PER"].f1_baseline, data["PER"].f1_finetuned) == (0.8928, 0.9596)
    assert data["PER"].support == 425
    assert (data["INST"].f1_baseline, data["INST"].f1_finetuned) == (0.0, 0.0)
    assert data["INST"].support == 7


def test_read_speedup_on_real_files() -> None:
    """Mediane e min-max dei tempi, nell'ordine 1/2/4 worker + riferimento."""
    data = plots.read_speedup(RESULTS)
    assert [p.config for p in data] == [
        "workers_1",
        "workers_2",
        "workers_4",
        "reference_4threads",
    ]
    assert [p.label for p in data] == [
        "1 worker",
        "2 worker",
        "4 worker",
        "1 processo × 4 thread",
    ]
    four = data[2]
    assert four.total == plots.Stat(108.7778, 106.9890, 113.4998)
    assert four.predict == plots.Stat(83.3299, 82.9109, 88.1624)


def test_read_batch_on_real_files() -> None:
    """Throughput noto per batch 8 e min-max di batch 1."""
    data = {p.batch_size: p.throughput for p in plots.read_batch(RESULTS)}
    assert list(data) == list(config.BENCHMARK_BATCH_SIZES)
    assert data[8].median == 3.0218
    assert (data[1].low, data[1].high) == (2.6872, 2.7190)


def test_plot_f1_bars_labels_and_order() -> None:
    """Larghezze delle barre = F1 letti; etichette con n=support, in ordine."""
    data = [
        plots.ClassF1(name, 0.1 + i / 100, 0.5 + i / 100, 10 + i)
        for i, name in enumerate(config.ENTITY_CLASSES)
    ]
    fig = plots.plot_f1(data)
    ax = fig.axes[0]
    widths = [patch.get_width() for patch in ax.patches]
    assert len(widths) == 28
    assert widths[:14] == pytest.approx([c.f1_baseline for c in data])
    assert widths[14:] == pytest.approx([c.f1_finetuned for c in data])
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == [f"{c.name} (n={c.support})" for c in data]
    assert labels[0].startswith(config.ENTITY_CLASSES[0])
    assert ax.yaxis_inverted()
    assert ax.get_xlim() == (0.0, 1.0)


def test_plot_f1_on_real_files_has_known_label() -> None:
    """Con i dati veri la prima etichetta è PER (n=425)."""
    fig = plots.plot_f1(plots.read_f1(RESULTS))
    assert fig.axes[0].get_yticklabels()[0].get_text() == "PER (n=425)"


def test_plot_speedup_heights_are_medians() -> None:
    """Le altezze delle barre sono le mediane: prima i totali, poi le predizioni."""
    data = plots.read_speedup(RESULTS)
    heights = [patch.get_height() for patch in plots.plot_speedup(data).axes[0].patches]
    assert heights[:4] == pytest.approx([p.total.median for p in data])
    assert heights[4:] == pytest.approx([p.predict.median for p in data])
    assert heights[2] == pytest.approx(108.7778)
    assert heights[6] == pytest.approx(83.3299)


def test_plot_speedup_labels_use_decimal_comma() -> None:
    """Il valore sopra la barra ha un decimale e la virgola italiana."""
    ax = plots.plot_speedup(plots.read_speedup(RESULTS)).axes[0]
    texts = {t.get_text() for t in ax.texts}
    assert {"108,8", "83,3", "175,5"} <= texts


def test_plot_throughput_points_are_medians() -> None:
    """I punti della linea sono le mediane, il batch usato è annotato."""
    data = plots.read_batch(RESULTS)
    ax = plots.plot_throughput(data).axes[0]
    assert list(ax.lines[0].get_ydata()) == pytest.approx(
        [p.throughput.median for p in data]
    )
    assert list(ax.lines[0].get_xdata()) == list(range(len(data)))
    texts = [t.get_text() for t in ax.texts]
    assert "batch usato" in texts
    assert "3,18" in texts  # 3.1750 arrotondato per eccesso, non 3,17


def test_main_writes_three_deterministic_pngs(tmp_path: Path) -> None:
    """main crea esattamente i 3 PNG; due esecuzioni danno byte identici."""
    first, second = tmp_path / "a", tmp_path / "b"
    plots.main(["--results-dir", str(RESULTS), "--out-dir", str(first)])
    plots.main(["--results-dir", str(RESULTS), "--out-dir", str(second)])
    assert {p.name for p in first.iterdir()} == PNG_NAMES
    for name in PNG_NAMES:
        content = (first / name).read_bytes()
        assert content.startswith(b"\x89PNG\r\n\x1a\n")
        assert content == (second / name).read_bytes()
        assert b"tEXt" not in content


def _copy_results(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(RESULTS, target, ignore=shutil.ignore_patterns("figures"))
    return target


def _edit(name: str, change: Callable[[str], str]) -> Callable[[Path], None]:
    def apply(directory: Path) -> None:
        path = directory / name
        path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")

    return apply


def _drop_line(prefix: str) -> Callable[[str], str]:
    return lambda text: "".join(
        line for line in text.splitlines(keepends=True) if not line.startswith(prefix)
    )


COMPARISON = config.COMPARISON_FILE_TEMPLATE.format(split="test")
SPEEDUP_RUNS = config.BENCHMARK_RUNS_FILE_TEMPLATE.format(name="speedup")
BATCH_SUMMARY = config.BENCHMARK_SUMMARY_FILE_TEMPLATE.format(name="batch")


@pytest.mark.parametrize(
    ("edit", "reader", "message"),
    [
        (_edit(COMPARISON, _drop_line("MYTH,")), plots.read_f1, "MYTH"),
        (
            _edit(
                COMPARISON, lambda t: t.replace("PER,0.8417,0.9506,0.8928", "PER,a,b,x")
            ),
            plots.read_f1,
            r"riga 4, colonna 'f1_baseline'",
        ),
        (
            _edit(COMPARISON, lambda t: t.replace("f1_finetuned", "f1_ft")),
            plots.read_f1,
            "colonna mancante: 'f1_finetuned'",
        ),
        (
            _edit(COMPARISON, lambda t: re.sub(r",425$", ",", t, flags=re.M)),
            plots.read_f1,
            "cella vuota",
        ),
        (
            _edit(COMPARISON, lambda t: re.sub(r",425$", ",425.5", t, flags=re.M)),
            plots.read_f1,
            "support non intero",
        ),
        (
            _edit(SPEEDUP_RUNS, _drop_line("3,workers_4")),
            plots.read_speedup,
            "workers_4",
        ),
        (
            _edit(BATCH_SUMMARY, _drop_line("batch_8,")),
            plots.read_batch,
            "batch_8",
        ),
    ],
)
def test_malformed_results_raise(
    tmp_path: Path,
    edit: Callable[[Path], None],
    reader: Callable[[Path], object],
    message: str,
) -> None:
    """Riga, colonna o valore mancante o errato → MalformedResultsError."""
    directory = _copy_results(tmp_path)
    reader(directory)  # i file copiati non modificati sono validi
    edit(directory)
    with pytest.raises(plots.MalformedResultsError, match=message):
        reader(directory)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Un file assente solleva FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        plots.read_f1(tmp_path)
