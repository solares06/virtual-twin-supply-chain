from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Any

import numpy as np

from twin_core.engine import SimulationEngine


@dataclass
class RiskMetrics:
    """
    Utility for computing OpVaR and CVaR from P&L distributions.
    """

    confidence_level: float = 0.99

    def summarize(self, pnl_results: np.ndarray) -> Dict[str, float]:
        """
        Given an array of end-of-horizon P&L values, compute VaR and CVaR.
        Positive numbers are profits; losses are negative.
        """
        if pnl_results.size == 0:
            return {"var": 0.0, "cvar": 0.0}

        alpha = 1.0 - self.confidence_level
        var_threshold = np.percentile(pnl_results, alpha * 100.0)
        tail = pnl_results[pnl_results <= var_threshold]
        cvar = float(tail.mean()) if tail.size > 0 else float(var_threshold)

        # Report VaR/CVaR in loss terms (positive numbers) and cap at 0 for profits.
        var_loss = float(-var_threshold) if var_threshold < 0 else 0.0
        cvar_loss = float(-cvar) if cvar < 0 else 0.0

        return {
            "var": var_loss,
            "cvar": cvar_loss,
            "var_threshold_pnl": float(var_threshold),
            "cvar_mean_pnl": float(cvar),
        }


def compute_var_cvar(
    results: np.ndarray,
    alpha: float = 0.99,
) -> Dict[str, float]:
    """
    Functional wrapper around RiskMetrics.summarize for convenience.
    """
    rm = RiskMetrics(confidence_level=alpha)
    return rm.summarize(results)


def run_monte_carlo(
    build_engine_fn: Callable[[int], SimulationEngine],
    num_paths: int = 1000,
    days: int = 365,
    seed: int | None = None,
) -> Dict[str, Any]:
    """
    Generic Monte Carlo wrapper that repeatedly builds a SimulationEngine,
    runs a single path, and stores end-of-horizon P&L and diagnostics.
    """
    from tqdm import trange

    rng = np.random.default_rng(seed)
    pnl = np.zeros(num_paths, dtype=float)

    for i in trange(num_paths, desc="Monte Carlo"):
        engine_seed = int(rng.integers(0, 1_000_000))
        engine = build_engine_fn(engine_seed)
        summary = engine.run_single_path(days=days)
        pnl[i] = float(summary.get("pnl_net_profit", 0.0))

    return {"pnl": pnl}

