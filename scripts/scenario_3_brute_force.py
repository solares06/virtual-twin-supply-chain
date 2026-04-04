"""
Scenario 3: The Brute-Force Buffer (High Inventory, Heavy Shocks)
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from twin_core.engine import SimulationEngine
from finance_layer.risk_metrics import RiskMetrics
from quant_layer.shock_injector import RuleBasedShockInjector
from twin_config import REPORTS_DIR

def main() -> None:
    print("--- SCENARIO 3: The Brute-Force Buffer ---")
    print("Running 1000 paths... Please wait.")
    
    # 1. Setup the Engine
    engine = SimulationEngine(time_horizon_days=365, seed=42)
    engine.initialize_linear_chain()
    
    # 2. Modify the Warehouse for Brute-Force Hoarding
    warehouse = engine.nodes["warehouse_1"]
    warehouse.reorder_point_s = 600.0  # Tripled from default lean
    warehouse.order_up_to_S = 1500.0   # Significantly higher ceiling
    
    # 3. Attach the Black Swan shocks
    engine.shock_injector = RuleBasedShockInjector(
        port_closure_prob_per_day=0.05, 
        delay_days_if_shocked=14,       
        cost_multiplier_if_shocked=5.0, 
        seed=42
    )
    
    # 4. Run 1,000 parallel universes
    mc_results = engine.run_monte_carlo(num_paths=1000, days=365)
    pnl_results: np.ndarray = mc_results["pnl_results"]

    # 5. Calculate Risk Metrics
    metrics = RiskMetrics(confidence_level=0.99).summarize(pnl_results)
    
    print(f"\nMean Net Profit:           ${pnl_results.mean():,.2f}")
    print(f"99% Worst-Case P&L (VaR):  ${metrics['var_threshold_pnl']:,.2f}")
    print(f"Average of Worst 1% (ES):  ${metrics['cvar_mean_pnl']:,.2f}")

    # 6. Generate and Save the Graph
    plt.figure(figsize=(8, 5))
    
    # Plot the histogram in a heavy, safe color (steelblue)
    sns.histplot(pnl_results, kde=True, stat="density", color="steelblue", alpha=0.6)
    
    # Draw vertical lines for our Risk Thresholds
    plt.axvline(metrics['var_threshold_pnl'], color="red", linestyle="--", linewidth=2, 
                label=f"99% VaR Threshold (${metrics['var_threshold_pnl']:,.0f})")
    plt.axvline(metrics['cvar_mean_pnl'], color="darkred", linestyle=":", linewidth=2, 
                label=f"99% CVaR Average (${metrics['cvar_mean_pnl']:,.0f})")
    
    plt.xlabel("End-of-year P&L")
    plt.ylabel("Density")
    plt.title("Scenario 3: Brute-Force Buffer under Black Swan Shocks")
    plt.legend()
    plt.tight_layout()
    
    out_path = REPORTS_DIR / "scenario_3_brute_force.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    print(f"Plot successfully saved to: {out_path}")

if __name__ == "__main__":
    main()