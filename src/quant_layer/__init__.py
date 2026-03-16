from .data_ingestion import (
    load_fred_series,
    load_kaggle_logistics_data,
    build_shock_training_dataset,
)
from .bnn_model import BNNShockModel
from .shock_injector import RuleBasedShockInjector, MLShockInjector

__all__ = [
    "load_fred_series",
    "load_kaggle_logistics_data",
    "build_shock_training_dataset",
    "BNNShockModel",
    "RuleBasedShockInjector",
    "MLShockInjector",
]
"""
Quantitative layer for macro shocks.

Contains:
- Data ingestion from FRED / Kaggle
- Bayesian neural network models for shock distributions
- ShockInjector that plugs into the SimulationEngine
"""

