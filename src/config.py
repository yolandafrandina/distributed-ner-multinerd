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

# Checkpoint GLiNER (F1) fissato per revisione: i pesi sono bloccati, il tokenizer
# dell'encoder no (gliner non gli inoltra la revisione) e se ne registra la
# revisione letta dalla cache nei report.
MODEL_ID: Final[str] = "urchade/gliner_multi-v2.1"
MODEL_REVISION: Final[str] = "443d26d654e0324125a96bebd8e796c14ff2efe6"
BASELINE_NAME: Final[str] = "baseline"

# Predizione: parametri del decoder di gliner e dimensione del batch. Il batch
# cambia gli score di circa 1e-5 (padding): va tenuto fisso e registrato.
FLAT_NER: Final[bool] = True
MULTI_LABEL: Final[bool] = False
PREDICTION_BATCH_SIZE: Final[int] = 8

# Griglia delle soglie della baseline, scritta come letterali (nessuna somma di
# float). Si predice una sola volta alla soglia minima e si filtra con score > t.
THRESHOLD_GRID: Final[tuple[float, ...]] = (
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
)

# Dizionari codice MultiNERD → prompt: LABEL_PROMPTS[stile][lingua]. Scritti prima
# della misura e non più ritoccati. L'ordine di stili e lingue è quello dello
# spareggio nella scelta della baseline.
LABEL_STYLES: Final[tuple[str, ...]] = ("simple", "specified")
LABEL_LANGUAGES: Final[tuple[str, ...]] = ("en", "it")
LABEL_PROMPTS: Final[dict[str, dict[str, dict[str, str]]]] = {
    "simple": {
        "en": {
            "PER": "person",
            "ORG": "organization",
            "LOC": "location",
            "ANIM": "animal",
            "CEL": "celestial body",
            "DIS": "disease",
            "EVE": "event",
            "FOOD": "food",
            "INST": "instrument",
            "MEDIA": "media",
            "MYTH": "mythological entity",
            "PLANT": "plant",
            "TIME": "time",
            "VEHI": "vehicle",
        },
        "it": {
            "PER": "persona",
            "ORG": "organizzazione",
            "LOC": "luogo",
            "ANIM": "animale",
            "CEL": "corpo celeste",
            "DIS": "malattia",
            "EVE": "evento",
            "FOOD": "cibo",
            "INST": "strumento",
            "MEDIA": "media",
            "MYTH": "entità mitologica",
            "PLANT": "pianta",
            "TIME": "tempo",
            "VEHI": "veicolo",
        },
    },
    "specified": {
        "en": {
            "PER": "person",
            "ORG": (
                "organization (company, institution, nationality, "
                "political or religious group)"
            ),
            "LOC": "location (place, city, country, facility)",
            "ANIM": "animal",
            "CEL": "celestial body (planet, star, galaxy)",
            "DIS": "disease",
            "EVE": "event (war, battle, sport event)",
            "FOOD": "food or drink",
            "INST": "instrument or tool",
            "MEDIA": (
                "media title (film, book, song, album, magazine, "
                "fictional character, language)"
            ),
            "MYTH": "mythological or religious figure",
            "PLANT": "plant",
            "TIME": "time period (era, century, year)",
            "VEHI": "vehicle",
        },
        "it": {
            "PER": "persona",
            "ORG": (
                "organizzazione (azienda, istituzione, nazionalità, "
                "gruppo politico o religioso)"
            ),
            "LOC": "luogo (località, città, paese, struttura)",
            "ANIM": "animale",
            "CEL": "corpo celeste (pianeta, stella, galassia)",
            "DIS": "malattia",
            "EVE": "evento (guerra, battaglia, evento sportivo)",
            "FOOD": "cibo o bevanda",
            "INST": "strumento o attrezzo",
            "MEDIA": (
                "titolo di opera (film, libro, canzone, album, rivista, "
                "personaggio di finzione, lingua)"
            ),
            "MYTH": "figura mitologica o religiosa",
            "PLANT": "pianta",
            "TIME": "periodo di tempo (epoca, secolo, anno)",
            "VEHI": "veicolo",
        },
    },
}

# Report della ricerca: un CSV per modello e split, costruito in un solo punto.
THRESHOLD_SEARCH_FILE_TEMPLATE: Final[str] = "threshold_search_{model}_{split}.csv"

# Combinazione scelta dalla ricerca della baseline (python -m src.model_wrapper).
# F7 usa gli stessi dizionari.
LABEL_STYLE: Final[str] = "simple"
LABEL_LANGUAGE: Final[str] = "en"
BASELINE_THRESHOLD: Final[float] = 0.75
