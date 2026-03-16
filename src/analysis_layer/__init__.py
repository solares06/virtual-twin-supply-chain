from .experiments import (
    build_lean_scenario,
    build_resilient_scenario,
    run_resilience_premium_experiment,
    run_efficiency_frontier_sweep,
)
from .visualization import (
    plot_pnl_distribution,
    plot_scenario_comparison,
    plot_working_capital_frontier,
)

__all__ = [
    "build_lean_scenario",
    "build_resilient_scenario",
    "run_resilience_premium_experiment",
    "run_efficiency_frontier_sweep",
    "plot_pnl_distribution",
    "plot_scenario_comparison",
    "plot_working_capital_frontier",
]
"""
Business analytics and visualization layer.

Contains:
- Scenario definitions (Lean vs Resilient, s/S sweeps)
- Visualization utilities for distributions and network risk
"""

