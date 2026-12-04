"""Configurazione centrale del progetto.

Questo modulo è l'unica fonte di verità per parametri e percorsi: gli altri
moduli li importano da qui invece di duplicarli. Il seed è fissato qui per
garantire la riproducibilità (requisito R6). L'import non ha effetti
collaterali: le cartelle non vengono create.
"""

from pathlib import Path
from typing import Final

SEED: Final[int] = 42

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
CACHE_DIR: Final[Path] = PROJECT_ROOT / "cache"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"

# Encoder di base del checkpoint GLiNER scelto in F1 (urchade/gliner_multi-v2.1).
# Deve coincidere con il campo "model_name" di gliner_config.json del checkpoint:
# GLiNER ne carica il tokenizer con questo identificativo.
ENCODER_NAME: Final[str] = "microsoft/mdeberta-v3-base"

# Dataset MultiNERD (sottoinsieme italiano), scaricato a revisione fissata
# con huggingface_hub: load_dataset("Babelscape/multinerd") offline fallisce.
DATASET_REPO_ID: Final[str] = "Babelscape/multinerd"
DATASET_REVISION: Final[str] = "2814b78e7af4b5a1f1886fe7ad49632de4d9dd25"
DATASET_FILES: Final[dict[str, str]] = {
    "train": "train/train_it.jsonl",
    "validation": "val/val_it.jsonl",
    "test": "test/test_it.jsonl",
}

SUBSET_SIZES: Final[dict[str, int]] = {"train": 4000, "validation": 500, "test": 1000}
MIN_SENTENCES_PER_CLASS: Final[int] = 50

# Tag MultiNERD: la posizione nella tupla è l'id numerico (dataset card).
MULTINERD_TAGS: Final[tuple[str, ...]] = (
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-ANIM",
    "I-ANIM",
    "B-BIO",
    "I-BIO",
    "B-CEL",
    "I-CEL",
    "B-DIS",
    "I-DIS",
    "B-EVE",
    "I-EVE",
    "B-FOOD",
    "I-FOOD",
    "B-INST",
    "I-INST",
    "B-MEDIA",
    "I-MEDIA",
    "B-MYTH",
    "I-MYTH",
    "B-PLANT",
    "I-PLANT",
    "B-TIME",
    "I-TIME",
    "B-VEHI",
    "I-VEHI",
)

# Unico punto in cui si esclude una classe. BIO ha 18 frasi nel train italiano
# (circa 0,2 attese nelle 1.000 di test): troppo poche per addestrarla o
# valutarla, quindi i suoi tag diventano "O".
EXCLUDED_CLASSES: Final[tuple[str, ...]] = ("BIO",)

ID2TAG: Final[tuple[str, ...]] = tuple(
    "O" if tag != "O" and tag[2:] in EXCLUDED_CLASSES else tag for tag in MULTINERD_TAGS
)

# Le 14 classi rimaste, nell'ordine della dataset card.
ENTITY_CLASSES: Final[tuple[str, ...]] = tuple(
    tag[2:]
    for tag in MULTINERD_TAGS
    if tag.startswith("B-") and tag[2:] not in EXCLUDED_CLASSES
)

# Valutazione. zero_division=0 rende esplicito ciò che "warn" farebbe in silenzio
# (valori a 0, ma con UndefinedMetricWarning); 1 gonfierebbe le medie.
EVAL_ZERO_DIVISION: Final[int] = 0
# Un JSON per valutazione e un CSV di confronto per split: i nomi sono costruiti
# in un solo punto, così scrittura e lettura non possono divergere.
METRICS_FILE_TEMPLATE: Final[str] = "metrics_{model}_{split}.json"
COMPARISON_FILE_TEMPLATE: Final[str] = "comparison_{split}.csv"
