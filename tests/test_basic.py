from __future__ import annotations

from twin_core.engine import SimulationEngine
from finance_layer.risk_metrics import compute_var_cvar
import numpy as np


def test_single_path_runs():
    engine = SimulationEngine(time_horizon_days=10, seed=1)
    engine.initialize_linear_chain()
    summary = engine.run_single_path(days=10)
    assert summary["days_simulated"] == 10.0
    assert summary["total_units_sold"] >= 0.0


def test_var_cvar_sign_convention():
    results = np.array([100.0, 50.0, -10.0, -20.0])
    metrics = compute_var_cvar(results, alpha=0.5)
    assert metrics["var"] >= 0.0
    assert metrics["cvar"] >= metrics["var"]

