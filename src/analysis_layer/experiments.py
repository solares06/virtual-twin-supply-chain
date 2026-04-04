from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from twin_core.engine import SimulationEngine
# FIXED IMPORT: We use RuleBasedShockInjector now!
from quant_layer.shock_injector import RuleBasedShockInjector
from finance_layer.risk_metrics import RiskMetrics


@dataclass
class ScenarioConfig:
    name: str
    warehouse_s: float
    warehouse_S: float
    dual_sourcing: bool = False


def build_engine_for_scenario(config: ScenarioConfig, seed: int = 42) -> SimulationEngine:
    """
    Create a SimulationEngine instance configured for a given scenario.
    """
    engine = SimulationEngine(time_horizon_days=365, seed=seed)
    engine.initialize_linear_chain()

    # Configure (s, S) policy
    warehouse = engine.nodes["warehouse_1"]
    warehouse.reorder_point_s = config.warehouse_s
    warehouse.order_up_to_S = config.warehouse_S

    # Simple dual-sourcing placeholder: tweak lead time.
    if config.dual_sourcing:
        route_sw = engine.routes["route_supplier_to_warehouse"]
        route_sw.standard_lead_time_days = max(route_sw.standard_lead_time_days - 3, 1)

    # Attach the Black Swan shocks so we can see the Resilience Premium!
    engine.shock_injector = RuleBasedShockInjector(
        port_closure_prob_per_day=0.05, 
        delay_days_if_shocked=14,       
        cost_multiplier_if_shocked=5.0, 
        seed=seed
    )
    return engine


def run_resilience_premium_experiment(
    days: int = 365,
    paths: int = 2000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Compare Lean vs Resilient configurations via Monte Carlo P&L distributions.
    """
    from finance_layer.ledger import FinancialLedger

    rng = np.random.default_rng(seed)

    lean_cfg = ScenarioConfig(name="lean", warehouse_s=200.0, warehouse_S=800.0, dual_sourcing=False)
    res_cfg = ScenarioConfig(name="resilient", warehouse_s=400.0, warehouse_S=1_200.0, dual_sourcing=True)

    results: Dict[str, np.ndarray] = {}
    for cfg in (lean_cfg, res_cfg):
        pnl = np.zeros(paths, dtype=float)
        for i in range(paths):
            engine_seed = int(rng.integers(0, 1_000_000))
            engine = build_engine_for_scenario(cfg, seed=engine_seed)
            engine.ledger = FinancialLedger()
            summary = engine.run_single_path(days=days)
            pnl[i] = summary.get("pnl_net_profit", 0.0)
        results[cfg.name] = pnl

    return results


def compute_efficient_frontier(
    s_values,
    days: int = 365,
    paths: int = 500,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sweep reorder point s and compute (avg working capital, OpVaR) pairs.
    """
    from finance_layer.ledger import FinancialLedger

    rng = np.random.default_rng(seed)
    working_capital = []
    opvar = []

    for s in s_values:
        pnl = np.zeros(paths, dtype=float)
        avg_wc_runs = np.zeros(paths, dtype=float)
        for i in range(paths):
            engine_seed = int(rng.integers(0, 1_000_000))
            engine = SimulationEngine(time_horizon_days=days, seed=engine_seed)
            engine.initialize_linear_chain()
            warehouse = engine.nodes["warehouse_1"]

            warehouse.upstream_supplier = engine.nodes["supplier_1"]
            warehouse.upstream_route = engine.routes["route_supplier_to_warehouse"]
            
            # Use the properly scaling S logic we built earlier
            warehouse.reorder_point_s = float(s)
            warehouse.order_up_to_S = float(s) + 500.0
            
            engine.ledger = FinancialLedger()
            summary = engine.run_single_path(days=days)
            pnl[i] = summary.get("pnl_net_profit", 0.0)
            avg_wc_runs[i] = summary.get("pnl_average_working_capital", 0.0)

        rm = RiskMetrics(confidence_level=0.99)
        metrics = rm.summarize(pnl)
        working_capital.append(avg_wc_runs.mean())
        opvar.append(metrics["var"])

    return np.array(working_capital), np.array(opvar)