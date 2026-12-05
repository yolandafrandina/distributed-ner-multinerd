"""Configurazione centrale del progetto.

Questo modulo è l'unica fonte di verità per parametri e percorsi: gli altri
moduli li importano da qui invece di duplicarli. Il seed è fissato qui per
garantire la riproducibilità (requisito R6). L'import non ha effetti
collaterali: le cartelle non vengono create.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

SEED: Final[int] = 42

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
CACHE_DIR: Final[Path] = PROJECT_ROOT / "cache"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
# Snapshot versionato dei risultati (F8.1): unica fonte dei grafici.
RESULTS_DIR: Final[Path] = PROJECT_ROOT / "results"
FIGURES_DIR: Final[Path] = RESULTS_DIR / "figures"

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
# Soglia a cui si predice una sola volta (D45): le soglie della griglia si
# applicano poi come filtro sugli score grezzi.
BASE_THRESHOLD: Final[float] = min(THRESHOLD_GRID)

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

# --- Training (F7) ---------------------------------------------------------
# Iperparametri passati a ``GLiNER.create_training_args`` (gliner 0.2.30,
# model.py:2544). Tutti espliciti, così un default di gliner non prende mai il
# posto di un valore scelto qui.

# Il gruppo "encoder" dell'ottimizzatore contiene solo ``projection`` (l'encoder
# di testo è congelato): learning_rate e others_lr coincidono. 5e-5 è il default
# di create_training_args e il lr_others del training originale (gliner_config.json).
LEARNING_RATE: Final[float] = 5e-5
OTHERS_LEARNING_RATE: Final[float] = 5e-5
# Default di create_training_args.
WEIGHT_DECAY: Final[float] = 0.01
OTHERS_WEIGHT_DECAY: Final[float] = 0.01
# Default di create_training_args (nel training originale: 3000 passi su 30000).
# warmup_ratio vale solo con warmup_steps == 0 (training/trainer.py:121).
LR_SCHEDULER_TYPE: Final[str] = "linear"
WARMUP_RATIO: Final[float] = 0.1
WARMUP_STEPS: Final[int] = 0
OPTIMIZER: Final[str] = "adamw_torch"  # default di gliner TrainingArguments
MAX_GRAD_NORM: Final[float] = 1.0  # default di create_training_args
TRAIN_BATCH_SIZE: Final[int] = 8  # default di create_training_args
EVAL_BATCH_SIZE: Final[int] = 8  # default di create_training_args
# -1 è obbligatorio: il default di gliner (10000) prevarrebbe sulle epoche.
MAX_STEPS: Final[int] = -1
# Con negatives 1.0 nessun masking ha effetto; "none" non consuma numeri casuali.
MASKING: Final[str] = "none"
NEGATIVES: Final[float] = 1.0
# Focal con alpha -1 e gamma 0 equivale alla BCE; reduction "sum" come gliner.
LOSS_TYPE: Final[str] = "focal"
FOCAL_LOSS_ALPHA: Final[float] = -1.0
FOCAL_LOSS_GAMMA: Final[float] = 0.0
LOSS_REDUCTION: Final[str] = "sum"
FP16: Final[bool] = False
BF16: Final[bool] = False
DATALOADER_NUM_WORKERS: Final[int] = 0
DATA_SEED: Final[int] = SEED
SAVE_STRATEGY: Final[str] = "no"  # nessun checkpoint intermedio
EVAL_STRATEGY: Final[str] = "epoch"
# loss di validation prima del training (epoca 0); campo di transformers
# training_args.py:1113, usato in trainer.py:1638-1639.
EVAL_ON_START: Final[bool] = True
LOGGING_STRATEGY: Final[str] = "epoch"
REPORT_TO: Final[str] = "none"


@dataclass(frozen=True)
class TrainProfile:
    """Profilo di training: dimensione del train, epoche e cartella dei pesi."""

    n_train_sentences: int
    epochs: int
    output_dir: Path


# Il validation è lo stesso (le 500 frasi campionate) in tutti i profili.
TRAIN_PROFILES: Final[dict[str, TrainProfile]] = {
    "full": TrainProfile(SUBSET_SIZES["train"], 3, MODELS_DIR / "full"),
    "reduced": TrainProfile(400, 1, MODELS_DIR / "reduced"),
}

TRAINABLE_WEIGHTS_FILE: Final[str] = "trainable_weights.safetensors"
TRAINING_METADATA_FILE: Final[str] = "training_metadata.json"
TRAINING_REPORT_TEMPLATE: Final[str] = "training_{profile}.json"
FINETUNED_NAME: Final[str] = "finetuned"
# Ordine fisso: baseline, poi fine-tuned (colonne del confronto, scelte di argparse).
MODEL_NAMES: Final[tuple[str, str]] = (BASELINE_NAME, FINETUNED_NAME)
# Pesi della Release `weights-v1` (GitHub). Il training completo è stato eseguito
# su Colab T4; il report è reports/training_full.json (``python main.py train
# --profile full``). load_finetuned legge anche training_metadata.json, quindi
# la Release pubblica entrambi i file.
_RELEASE_BASE_URL: Final[str] = (
    "https://github.com/yolandafrandina/distributed-ner-multinerd"
    "/releases/download/weights-v1/"
)
# trainable_weights.safetensors: 45.675.216 byte; SHA-256 calcolato sul file
# locale models/full/ (``sha256sum``) e coincidente con quello dei metadati.
WEIGHTS_URL: Final[str | None] = _RELEASE_BASE_URL + TRAINABLE_WEIGHTS_FILE
WEIGHTS_SHA256: Final[str | None] = (
    "0f9afd6d958eea3ec5acb406d712080bc9e8a4818bbda9b75fd5712045fd71b1"
)
# training_metadata.json: SHA-256 calcolato sul file locale models/full/.
METADATA_URL: Final[str | None] = _RELEASE_BASE_URL + TRAINING_METADATA_FILE
METADATA_SHA256: Final[str | None] = (
    "28cd604c075e26c6255a17040ef600616efc12d8a04c8d4f841f87430c87d0d9"
)
# Soglia scelta sul validation per il modello fine-tuned (micro F1 0,8298):
# reports/threshold_search_finetuned_validation.csv, generato da
# ``$env:OMP_NUM_THREADS=4; uv run python -m src.model_wrapper --model finetuned``.
FINETUNED_THRESHOLD: Final[float] = 0.55

# Motore multiprocesso (F5). 4 = core fisici dell'i7-1165G7 (8 thread logici):
# ogni worker usa 1 thread torch e il picco di RAM è circa 3,6 GiB a worker
# (peak_wset al caricamento, ricognizione F5 punto 4d: notes/ricognizione/f5_p4c.py).
# "spawn" è l'unico metodo su Windows (multiprocessing/context.py:329-350);
# su Linux il default di Python 3.11 sarebbe fork (context.py:274-327): lo si
# fissa per avere lo stesso comportamento su tutte le piattaforme.
NUM_WORKERS: Final[int] = 4
MAX_WORKERS: Final[int] = 4
START_METHOD: Final[str] = "spawn"
# Thread torch di ogni worker del motore (D62); entra nella chiave della cache.
WORKER_NUM_THREADS: Final[int] = 1

# Cache delle predizioni (F4): memoizzazione degli score grezzi a BASE_THRESHOLD,
# un file JSON per chiave in CACHE_DIR. Cambiare CACHE_FORMAT_VERSION invalida
# tutte le chiavi.
USE_CACHE: Final[bool] = True
CACHE_FORMAT_VERSION: Final[int] = 1

# Misure (F8, src/benchmark.py): solo sul validation. Il modello misurato è la
# baseline, che ha la stessa architettura del fine-tuned.
BENCHMARK_NAMES: Final[tuple[str, ...]] = ("cache", "speedup", "batch")
BENCHMARK_REPETITIONS: Final[int] = 3
BENCHMARK_WORKERS: Final[tuple[int, ...]] = (1, 2, 4)
# Thread torch del riferimento a un processo (i core fisici, come i worker).
BENCHMARK_REFERENCE_THREADS: Final[int] = 4
BENCHMARK_BATCH_SIZES: Final[tuple[int, ...]] = (1, 4, 8, 16, 32)
BENCHMARK_BATCH_SENTENCES: Final[int] = 160
BENCHMARK_SENTENCES: Final[int] = 500
BENCHMARK_CPU_SAMPLE_SECONDS: Final[float] = 1.0
BENCHMARK_MACHINE_FILE: Final[str] = "benchmark_machine.json"
BENCHMARK_RUNS_FILE_TEMPLATE: Final[str] = "benchmark_{name}_runs.csv"
BENCHMARK_SUMMARY_FILE_TEMPLATE: Final[str] = "benchmark_{name}_summary.csv"
BENCHMARK_SHARDS_FILE: Final[str] = "benchmark_speedup_shards.csv"


# Grafici (F8.1, src/plots.py): nomi dei PNG e parametri di rendering. Le
# dimensioni sono in pollici; dpi e figsize fissi rendono i PNG riproducibili.
PLOT_F1_FILE: Final[str] = "f1_per_classe.png"
PLOT_SPEEDUP_FILE: Final[str] = "speedup.png"
PLOT_THROUGHPUT_FILE: Final[str] = "throughput_batch.png"
PLOT_DPI: Final[int] = 150
PLOT_F1_FIGSIZE: Final[tuple[float, float]] = (6.5, 6.0)
PLOT_SPEEDUP_FIGSIZE: Final[tuple[float, float]] = (6.5, 4.2)
PLOT_THROUGHPUT_FIGSIZE: Final[tuple[float, float]] = (6.5, 4.0)
PLOT_FONT_FAMILY: Final[str] = "DejaVu Sans"
PLOT_FONT_SIZE: Final[float] = 9.5
PLOT_TITLE_SIZE: Final[float] = 11.0
PLOT_COLOR_BASELINE: Final[str] = "#8c8c8c"
PLOT_COLOR_FINETUNED: Final[str] = "#1f5fa8"
PLOT_COLOR_TOTAL: Final[str] = "#2a7f7f"
PLOT_COLOR_PREDICT: Final[str] = "#e08a1e"
PLOT_COLOR_HIGHLIGHT: Final[str] = "#c0392b"
