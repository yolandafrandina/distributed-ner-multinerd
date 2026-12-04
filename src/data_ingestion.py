"""Ingestione di MultiNERD (italiano) e campionamento dei subset.

I dati mantengono i codici MultiNERD (PER, LOC, ...): la traduzione in
linguaggio naturale avviene solo nella conversione verso il formato di gliner
(``to_gliner_example``), così il resto della pipeline non dipende dalla lingua
delle etichette. Nessuna correzione silenziosa: sequenze di tag incoerenti
sollevano ``InvalidTagSequenceError``.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from datasets import DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

from src import config


class InvalidTagSequenceError(ValueError):
    """Sequenza di ner_tags non valida (id sconosciuto o IOB2 violato)."""


class SamplingError(ValueError):
    """Campionamento impossibile con i parametri richiesti."""


class Span(NamedTuple):
    """Entità: indici di parola, ``end`` inclusivo."""

    start: int
    end: int
    label: str


@dataclass(frozen=True)
class Sentence:
    """Frase campionata.

    Conserva split e indice originale per poterla ritrovare nel dataset; i
    ner_tags originali non servono più dopo l'estrazione degli span.
    """

    split: str
    index: int
    tokens: tuple[str, ...]
    spans: tuple[Span, ...]


def download_split_files() -> dict[str, Path]:
    """Scarica (o recupera dalla cache) i tre file alla revisione fissata.

    La revisione fissa i dati nel tempo e permette l'uso offline.

    Returns:
        Mappa nome dello split → percorso locale del file jsonl.
    """
    return {
        split: Path(
            hf_hub_download(
                repo_id=config.DATASET_REPO_ID,
                filename=filename,
                repo_type="dataset",
                revision=config.DATASET_REVISION,
            )
        )
        for split, filename in config.DATASET_FILES.items()
    }


def load_splits(
    files: Mapping[str, Path], cache_dir: Path | None = None
) -> DatasetDict:
    """Legge i file jsonl con il loader "json" di datasets.

    Args:
        files: Mappa nome dello split → file jsonl.
        cache_dir: Cartella di cache di datasets (None = predefinita).

    Returns:
        DatasetDict con uno split per file.

    Raises:
        TypeError: Se load_dataset non restituisce un DatasetDict.
    """
    result = load_dataset(
        "json",
        data_files={name: str(path) for name, path in files.items()},
        cache_dir=None if cache_dir is None else str(cache_dir),
    )
    if not isinstance(result, DatasetDict):
        raise TypeError(
            f"load_dataset ha restituito {type(result).__name__}, "
            "atteso DatasetDict (data_files deve essere una mappa split → file)"
        )
    return result


def tags_to_spans(tag_ids: Sequence[int]) -> tuple[Span, ...]:
    """Converte id di tag in span, validando lo schema IOB2.

    Scansione lineare: un I-X è valido solo dopo B-X o I-X. I tag delle classi
    escluse diventano "O" (config.ID2TAG).

    Args:
        tag_ids: Id dei tag, uno per parola.

    Returns:
        Span con ``end`` inclusivo.

    Raises:
        InvalidTagSequenceError: Id fuori intervallo o I- orfano / con tipo
            diverso dal precedente.
    """
    spans: list[Span] = []
    start = -1
    label = ""
    for pos, tag_id in enumerate(tag_ids):
        if not 0 <= tag_id < len(config.ID2TAG):
            raise InvalidTagSequenceError(
                f"posizione {pos}: id {tag_id} fuori dall'intervallo "
                f"0-{len(config.ID2TAG) - 1}"
            )
        tag = config.ID2TAG[tag_id]
        if tag.startswith("I-") and label != tag[2:]:
            raise InvalidTagSequenceError(
                f"posizione {pos}: {tag} non segue B-{tag[2:]} o I-{tag[2:]}"
            )
        if tag.startswith("I-"):
            continue
        if label:
            spans.append(Span(start, pos - 1, label))
        start, label = (pos, tag[2:]) if tag.startswith("B-") else (-1, "")
    if label:
        spans.append(Span(start, len(tag_ids) - 1, label))
    return tuple(spans)


def build_sentence(
    split: str, index: int, tokens: Sequence[str], tag_ids: Sequence[int]
) -> Sentence:
    """Costruisce una Sentence indicando split e indice negli errori.

    Raises:
        InvalidTagSequenceError: Lunghezze diverse o tag non validi.
    """
    try:
        if len(tokens) != len(tag_ids):
            raise InvalidTagSequenceError(
                f"{len(tokens)} token ma {len(tag_ids)} ner_tags"
            )
        spans = tags_to_spans(tag_ids)
    except InvalidTagSequenceError as exc:
        raise InvalidTagSequenceError(f"{split}[{index}]: {exc}") from exc
    return Sentence(split, index, tuple(tokens), spans)


def _permutation(length: int, seed: int) -> np.ndarray:
    """Permutazione degli indici, uguale a Dataset.shuffle(seed) e senza cache."""
    return np.random.default_rng(seed).permutation(length)


def sample_with_class_minimum(
    class_sets: Sequence[frozenset[str]], n: int, minimum: int, seed: int
) -> list[int]:
    """Campiona n frasi garantendo almeno ``minimum`` frasi per classe.

    Algoritmo "quote prima, poi riempimento": le classi dalla più rara alla più
    frequente (a parità, ordine alfabetico) completano la propria quota
    scorrendo la permutazione; poi si riempie fino a n.

    Args:
        class_sets: Per ogni frase dello split, l'insieme delle sue classi.
        n: Numero di frasi da restituire.
        minimum: Frasi minime per classe.
        seed: Seed della permutazione.

    Returns:
        Indici ordinati per posizione nella permutazione.

    Raises:
        SamplingError: Classe con meno di ``minimum`` frasi nello split, o
            quote che superano n.
    """
    perm = [int(i) for i in _permutation(len(class_sets), seed)]
    freq: dict[str, int] = {}
    for classes in class_sets:
        for cls in classes:
            freq[cls] = freq.get(cls, 0) + 1
    chosen: list[int] = []
    chosen_set: set[int] = set()
    counts = dict.fromkeys(freq, 0)

    def add(idx: int) -> None:
        chosen.append(idx)
        chosen_set.add(idx)
        for cls in class_sets[idx]:
            counts[cls] += 1

    for cls in sorted(freq, key=lambda c: (freq[c], c)):
        if freq[cls] < minimum:
            raise SamplingError(
                f"la classe {cls} ha {freq[cls]} frasi, meno del minimo {minimum}"
            )
        for idx in perm:
            if counts[cls] >= minimum:
                break
            if idx not in chosen_set and cls in class_sets[idx]:
                add(idx)
    if len(chosen) > n:
        raise SamplingError(f"le quote richiedono {len(chosen)} frasi, più di n={n}")
    for idx in perm:
        if len(chosen) >= n:
            break
        if idx not in chosen_set:
            add(idx)
    if len(chosen) < n:
        raise SamplingError(f"lo split ha {len(class_sets)} frasi, meno di n={n}")
    position = {idx: pos for pos, idx in enumerate(perm)}
    return sorted(chosen, key=position.__getitem__)


def sample_random(length: int, n: int, seed: int) -> list[int]:
    """Primi n elementi della permutazione di ``length`` indici.

    Raises:
        SamplingError: Se n supera ``length``.
    """
    if n > length:
        raise SamplingError(f"lo split ha {length} frasi, meno di n={n}")
    return [int(i) for i in _permutation(length, seed)[:n]]


def _sentences(
    splits: DatasetDict, split: str, indices: Sequence[int]
) -> list[Sentence]:
    """Costruisce le Sentence degli indici dati leggendo solo ``split``."""
    data = splits[split]
    return [
        build_sentence(split, i, data[i]["tokens"], data[i]["ner_tags"])
        for i in indices
    ]


def build_subsets(
    splits: DatasetDict,
    sizes: Mapping[str, int] = config.SUBSET_SIZES,
    minimum: int = config.MIN_SENTENCES_PER_CLASS,
    seed: int = config.SEED,
    names: Sequence[str] = ("train", "validation", "test"),
) -> dict[str, list[Sentence]]:
    """Costruisce i subset di train, validation e test.

    Il train usa il minimo per classe; validation e test sono casuali, per
    conservare la distribuzione reale. Ogni subset legge solo il proprio split.

    Args:
        splits: Split caricati con ``load_splits``.
        sizes: Dimensione di ciascun subset.
        minimum: Frasi minime per classe nel train.
        seed: Seed della permutazione.
        names: Subset da costruire; gli altri non vengono letti (chi non deve
            toccare il test non lo carica e non lo chiede qui).

    Returns:
        Mappa nome dello split → frasi campionate.
    """
    result: dict[str, list[Sentence]] = {}
    if "train" in names:
        train = splits["train"]
        class_sets = [
            frozenset(s.label for s in tags_to_spans(tags))
            for tags in train["ner_tags"]
        ]
        result["train"] = _sentences(
            splits,
            "train",
            sample_with_class_minimum(class_sets, sizes["train"], minimum, seed),
        )
    for name in ("validation", "test"):
        if name in names:
            indices = sample_random(len(splits[name]), sizes[name], seed)
            result[name] = _sentences(splits, name, indices)
    return result


def to_gliner_example(
    sentence: Sentence, label_names: Mapping[str, str]
) -> dict[str, Any]:
    """Converte una frase nel formato di training di gliner.

    ``ner_labels`` fissa le etichette del prompt (tutte quelle del dizionario,
    nell'ordine in cui ``model_wrapper.predict_scored`` le passa a gliner in
    predizione): senza, gliner ne campionerebbe un sottoinsieme a ogni
    esempio (gliner 0.2.30, data_processing/processor.py:352-356).

    Args:
        sentence: Frase con codici MultiNERD.
        label_names: Dizionario codice → nome in linguaggio naturale.

    Returns:
        ``{"tokenized_text": [...], "ner": [[start, end, nome], ...],
        "ner_labels": [nome, ...]}``.

    Raises:
        KeyError: Se un codice non è nel dizionario.
    """
    return {
        "tokenized_text": list(sentence.tokens),
        "ner": [[s.start, s.end, label_names[s.label]] for s in sentence.spans],
        "ner_labels": list(label_names.values()),
    }


def _fingerprint(subset: Sequence[Sentence]) -> str:
    """SHA-256 della lista ordinata degli indici."""
    text = ",".join(str(i) for i in sorted(s.index for s in subset))
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    """Scarica, campiona e stampa un riepilogo dei subset."""
    splits = load_splits(download_split_files())
    subsets = build_subsets(splits)
    print(f"revisione: {config.DATASET_REVISION}")
    for name, subset in subsets.items():
        print(f"\n[{name}] frasi: {len(subset)}")
        for cls in config.ENTITY_CLASSES:
            n_sent = sum(any(s.label == cls for s in x.spans) for x in subset)
            n_ent = sum(s.label == cls for x in subset for s in x.spans)
            print(f"  {cls:6} frasi={n_sent:5} entità={n_ent:5}")
        print(f"  senza entità: {sum(not x.spans for x in subset)}")
        print(f"  sha256 indici: {_fingerprint(subset)}")
    tokens = {n: {s.tokens for s in sub} for n, sub in subsets.items()}
    print("\nfrasi con token identici tra subset:")
    for a, b in (("train", "test"), ("train", "validation"), ("validation", "test")):
        shared = sum(s.tokens in tokens[b] for s in subsets[a])
        print(f"  {a}-{b}: {shared}")


if __name__ == "__main__":
    main()
