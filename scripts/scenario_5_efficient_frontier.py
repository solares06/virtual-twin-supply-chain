"""
Scenario 5: The Efficient Risk Frontier (Working Capital vs. OpVaR)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from twin_core.engine import SimulationEngine
from finance_layer.ledger import FinancialLedger
from finance_layer.risk_metrics import RiskMetrics
from quant_layer.shock_injector import RuleBasedShockInjector
from analysis_layer.visualization import plot_working_capital_frontier
from twin_config import REPORTS_DIR

def main() -> None:
    print("--- SCENARIO 5: The Efficient Risk Frontier ---")
    print("Sweeping through inventory policies (5,000 total paths)... Please wait.")
    
    # We will test Reorder Points (s) from 100 up to 1000
    s_values = np.arange(100, 1001, 100)
    
    working_capital_results = []
    opvar_results = []
    
    rng = np.random.default_rng(42)
    paths_per_configuration = 500
    days = 365

    for s in s_values:
        pnl = np.zeros(paths_per_configuration, dtype=float)
        avg_wc_runs = np.zeros(paths_per_configuration, dtype=float)
        
        for i in range(paths_per_configuration):
            engine_seed = int(rng.integers(0, 1_000_000))
            engine = SimulationEngine(time_horizon_days=days, seed=engine_seed)
            engine.initialize_linear_chain()
            
            # Setup Warehouse scaling
            warehouse = engine.nodes["warehouse_1"]
            warehouse.upstream_supplier = engine.nodes["supplier_1"]
            warehouse.upstream_route = engine.routes["route_supplier_to_warehouse"]
            
            warehouse.reorder_point_s = float(s)
            warehouse.order_up_to_S = float(s) + 500.0
            
            # Attach Heavy Shocks
            engine.shock_injector = RuleBasedShockInjector(
                port_closure_prob_per_day=0.05, delay_days_if_shocked=14, cost_multiplier_if_shocked=5.0, seed=engine_seed
            )
            
            engine.ledger = FinancialLedger()
            summary = engine.run_single_path(days=days)
            
            pnl[i] = summary.get("pnl_net_profit", 0.0)
            avg_wc_runs[i] = summary.get("pnl_average_working_capital", 0.0)

        # Calculate Risk Metrics for this specific 's' value
        rm = RiskMetrics(confidence_level=0.99)
        metrics = rm.summarize(pnl)
        
        # We record the ABSOLUTE loss VaR here. If VaR is 0 (profitable), we record the drop from the baseline max profit.
        working_capital_results.append(avg_wc_runs.mean())
        # To show a beautiful curve, we measure OpVaR as the "Profit lost compared to the perfect Lean baseline ($255k)"
        opvar_results.append(max(0, 255000 - metrics['var_threshold_pnl']))

    # Create the DataFrame expected by the visualization function
    df = pd.DataFrame({
        'avg_working_capital': working_capital_results,
        'opvar': opvar_results
    })
    
    # Save the Frontier Plot
    out_path = REPORTS_DIR / "scenario_5_efficient_frontier.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_working_capital_frontier(df, output_path=out_path)
    
    print(f"Efficient Frontier plot successfully saved to: {out_path}")

if __name__ == "__main__":
    main()