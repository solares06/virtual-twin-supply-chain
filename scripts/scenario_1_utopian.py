"""
Scenario 1: The Utopian Baseline (Lean Network, No Shocks)
"""
from __future__ import annotations
import numpy as np
from twin_core.engine import SimulationEngine
from finance_layer.risk_metrics import RiskMetrics

def main() -> None:
    print("--- SCENARIO 1: The Utopian Baseline ---")
    
    # 1. Setup the Lean Engine (s=300, S=1000 by default)
    engine = SimulationEngine(time_horizon_days=365, seed=42)
    engine.initialize_linear_chain()
    
    # NOTE: We purposefully DO NOT attach the shock_injector here.
    # This leaves the network in a perfectly stable environment.
    
    # 2. Run 1,000 parallel universes
    mc_results = engine.run_monte_carlo(num_paths=1000, days=365)
    pnl_results: np.ndarray = mc_results["pnl_results"]

    # 3. Calculate Risk Metrics
    metrics = RiskMetrics(confidence_level=0.99).summarize(pnl_results)
    
    print(f"Mean Net Profit:           ${pnl_results.mean():,.2f}")
    print(f"99% Worst-Case P&L (VaR):  ${metrics['var_threshold_pnl']:,.2f}")
    print(f"Average of Worst 1% (ES):  ${metrics['cvar_mean_pnl']:,.2f}")

if __name__ == "__main__":
    main()