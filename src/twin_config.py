from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class LoggingConfig:
    level: int = logging.INFO


def get_rng(seed: int | None = None) -> np.random.Generator:
    """Return a NumPy random generator with a sensible default seed."""
    if seed is None:
        seed = DEFAULT_RANDOM_SEED
    return np.random.default_rng(seed)


def configure_logging(level: int | None = None) -> None:
    """Configure root logging for simple console output."""
    if level is None:
        level = LoggingConfig().level
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
