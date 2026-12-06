"""
Pawnder (PressureLab) - Configuration & Constants
"""
import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CANDIDATE_BANK_DIR = DATA_DIR / "candidate_bank"
MODELS_DIR = BASE_DIR / "models_saved"
# Per-user artifacts. Keeping these separate is what makes training personal:
# one user's blunders must never be served to another user.
USER_BANK_DIR = CANDIDATE_BANK_DIR / "users"
USER_PROFILE_DIR = PROCESSED_DATA_DIR / "user_profiles"
USER_MODEL_DIR = MODELS_DIR / "users"
# Phase 2: versioned champion/challenger copies, live monitoring state, new
# data batches waiting for retraining, and the frozen evaluation set.
REGISTRY_DIR = MODELS_DIR / "registry"
MONITORING_DIR = DATA_DIR / "monitoring"
INCOMING_DIR = DATA_DIR / "incoming"
EVAL_DIR = DATA_DIR / "eval"
FIXED_TEST_SET_PATH = EVAL_DIR / "fixed_test_set.json"

for d in [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CANDIDATE_BANK_DIR,
    USER_BANK_DIR,
    USER_PROFILE_DIR,
    MODELS_DIR,
    USER_MODEL_DIR,
    REGISTRY_DIR,
    MONITORING_DIR,
    INCOMING_DIR,
    EVAL_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    PROJECT_NAME: str = "Pawnder - PressureLab Chess Practice"
    API_PREFIX: str = "/api"
    DEFAULT_TIME_CONTROL: str = "600"  # 10+0 rapid (600 seconds)
    CHESS_COM_USER_AGENT: str = "PawnderMLOps/1.0 (contact: admin@pawnder.local)"
    
    # Engine Settings
    STOCKFISH_PATH: str = os.getenv("STOCKFISH_PATH", "")
    DEFAULT_ENGINE_DEPTH: int = 12
    DEFAULT_BLUNDER_THRESHOLD_CP: int = 150
    DEFAULT_WIN_PROB_DROP_THRESHOLD: float = 0.20

    # DagsHub & MLflow tracking
    DAGSHUB_REPO_OWNER: str = "Shayan-Qadir"
    DAGSHUB_REPO_NAME: str = "Pawnder"
    MLFLOW_TRACKING_URI: str = os.getenv(
        "MLFLOW_TRACKING_URI", "https://dagshub.com/Shayan-Qadir/Pawnder.mlflow"
    )
    
    # Model parameters
    BOARD_CHANNELS: int = 14  # 6 white pieces, 6 black pieces, active color, castling/rights
    EMBEDDING_DIM: int = 128
    HISTORY_HIDDEN_DIM: int = 256
    CLOCK_BUCKETS: list[str] = ["0-30s", "30-60s", "60-120s", "120s+"]
    RATING_BANDS: list[str] = ["<1000", "1000-1200", "1200-1400", "1400-1600", "1600-1800", "1800+"]

    # Phase 2 operations. OPS_TOKEN protects the mutating /api/ops endpoints on a
    # public deployment (send it as the X-Ops-Token header); empty = open (local).
    REGISTERED_MODEL_NAME: str = "pawnder-scenario-ranker"
    OPS_TOKEN: str = os.getenv("OPS_TOKEN", "")
    AUTO_RETRAIN: bool = os.getenv("AUTO_RETRAIN", "true").lower() in ("1", "true", "yes")


settings = Settings()
