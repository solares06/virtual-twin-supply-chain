"""
CLI entrypoint to generate the Lean vs Resilient P&L comparison plot.
"""

from __future__ import annotations
import sys
import traceback

from twin_config import REPORTS_DIR
from analysis_layer.experiments import run_resilience_premium_experiment
from analysis_layer.visualization import plot_scenario_comparison

def main() -> None:
    print("Running Lean vs Resilient Monte Carlo (2000 paths each)... This may take a minute.")
    
    try:
        # Run the experiment comparing the two ScenarioConfigs
        results = run_resilience_premium_experiment(days=365, paths=2000, seed=42)
        
        lean_pnl = results["lean"]
        resilient_pnl = results["resilient"]
        
        # Use the absolute path from your config
        out_path = REPORTS_DIR / "resilience_premium.png"
        
        print(f"Creating directories for: {out_path.resolve()}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Plotting results...")
        plot_scenario_comparison(
            lean_pnl=lean_pnl, 
            resilient_pnl=resilient_pnl, 
            alpha=0.99,
            output_path=out_path
        )
        print("Done! The plot was successfully saved.")
        
    except Exception as e:
        print("\n--- ERROR ENCOUNTERED ---")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()