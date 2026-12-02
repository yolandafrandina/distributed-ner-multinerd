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
