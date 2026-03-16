"""
CLI entrypoint to run a Monte Carlo experiment and print basic risk metrics.
"""

from __future__ import annotations

import argparse

import numpy as np

from twin_core.engine import SimulationEngine
from finance_layer.risk_metrics import RiskMetrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Monte Carlo OpVaR simulation.")
    parser.add_argument("--days", type=int, default=365, help="Days per path.")
    parser.add_argument("--paths", type=int, default=1000, help="Number of Monte Carlo paths.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = SimulationEngine(time_horizon_days=args.days, seed=args.seed)
    engine.initialize_linear_chain()
    mc_results = engine.run_monte_carlo(num_paths=args.paths, days=args.days)
    pnl_results: np.ndarray = mc_results["pnl_results"]

    metrics = RiskMetrics(confidence_level=0.99).summarize(pnl_results)
    print("Monte Carlo results:")
    print(f"Mean P&L: {pnl_results.mean():.2f}")
    print(f"VaR (99%): {metrics['var']:.2f}")
    print(f"CVaR (99%): {metrics['cvar']:.2f}")


if __name__ == "__main__":
    main()

