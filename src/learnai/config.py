"""Central configuration and reproducibility constants for LearnAI."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PRIVATE_DATA_DIR = DATA_DIR / "private"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / ".cache"

RANDOM_SEED = 439


@dataclass(frozen=True)
class ExperimentConfig:
    """Hyperparameters tuned on dev and frozen prior to the locked test run."""

    seed: int = RANDOM_SEED
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_tokens: int = 300
    chunk_overlap: int = 50
    top_k_chunks: int = 4
    ppr_alpha: float = 0.25
    synonym_threshold: float = 0.80
    max_api_budget_gbp: float = 10.0
