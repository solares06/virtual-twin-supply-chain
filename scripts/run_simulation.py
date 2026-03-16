"""
CLI entrypoint to run a single simulation path or a small Monte Carlo run
using the core SimulationEngine.
"""

from __future__ import annotations

import argparse

from twin_core.engine import SimulationEngine
from finance_layer.ledger import FinancialLedger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run supply chain simulation.")
    parser.add_argument("--days", type=int, default=365, help="Number of days to simulate.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = SimulationEngine(time_horizon_days=args.days, seed=args.seed)
    engine.initialize_linear_chain()
    engine.ledger = FinancialLedger()
    summary = engine.run_single_path(days=args.days)
    print("Simulation summary:")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

