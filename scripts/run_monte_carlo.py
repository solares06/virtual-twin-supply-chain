"""
CLI entrypoint to run a Monte Carlo experiment and print basic risk metrics.
"""

from __future__ import annotations
import argparse
import numpy as np

from twin_core.engine import SimulationEngine
from finance_layer.risk_metrics import RiskMetrics
# ADD THIS IMPORT
from quant_layer.shock_injector import RuleBasedShockInjector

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
    
    # ADD THIS LINE: Unleash the macro-shocks
    # ADD THIS LINE: Unleash the Black Swan events
    engine.shock_injector = RuleBasedShockInjector(
        port_closure_prob_per_day=0.05,  # 5% chance of disruption EVERY day
        delay_days_if_shocked=14,        # 2 full weeks of blocked inventory per shock!
        cost_multiplier_if_shocked=5.0,  # 5x surge pricing on freight
        seed=args.seed
    )

    mc_results = engine.run_monte_carlo(num_paths=args.paths, days=args.days)
    pnl_results: np.ndarray = mc_results["pnl_results"]

    metrics = RiskMetrics(confidence_level=0.99).summarize(pnl_results)
    
    print("\n--- Monte Carlo Risk Report ---")
    print(f"Mean P&L:                  ${pnl_results.mean():,.2f}")
    print(f"99% Worst-Case P&L:        ${metrics['var_threshold_pnl']:,.2f}  <-- This is the profit in your 1% worst scenarios")
    print(f"Average of Worst 1% (ES):  ${metrics['cvar_mean_pnl']:,.2f}")
    print(f"Absolute VaR (Loss > $0):  ${metrics['var']:,.2f}")


if __name__ == "__main__":
    main()