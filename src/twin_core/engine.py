from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .nodes import Supplier, Warehouse, Retailer
from .routes import TransitRoute


@dataclass
class SimulationEngine:
    """
    Coordinates the daily evolution of the supply chain network.
    """

    time_horizon_days: int = 365
    seed: Optional[int] = None
    nodes: Dict[str, object] = field(default_factory=dict)
    routes: Dict[str, TransitRoute] = field(default_factory=dict)
    shock_injector: Optional[object] = None  # Will be typed later
    ledger: Optional[object] = None  # Set in Sprint 2

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------------
    # Network construction helpers
    # ------------------------------------------------------------------
    def initialize_linear_chain(self) -> None:
        """
        Build a simple 1-supplier -> 1-warehouse -> 1-retailer chain.
        """
        supplier = Supplier(
            node_id="supplier_1",
            location="Asia",
            inventory_level=0.0,
        )
        warehouse = Warehouse(
            node_id="warehouse_1",
            location="US_West",
            inventory_level=500.0,
            inventory_capacity=10_000.0,
            reorder_point_s=300.0,
            order_up_to_S=1_000.0,
        )
        retailer = Retailer(
            node_id="retailer_1",
            location="US_West",
            inventory_level=200.0,
            daily_demand_mean=100.0,
        )

        route_sw = TransitRoute(
            route_id="route_supplier_to_warehouse",
            origin=supplier,
            destination=warehouse,
            standard_lead_time_days=7,
            transit_cost_per_unit=1.0,
        )
        route_wr = TransitRoute(
            route_id="route_warehouse_to_retailer",
            origin=warehouse,
            destination=retailer,
            standard_lead_time_days=2,
            transit_cost_per_unit=0.5,
        )

        # Register upstream relationships for (s, S) policy
        warehouse.upstream_supplier = supplier
        warehouse.upstream_route = route_sw

        # THIS IS FOR RETAILER
        retailer.upstream_node = warehouse
        retailer.upstream_route = route_wr

        self.nodes = {
            supplier.node_id: supplier,
            warehouse.node_id: warehouse,
            retailer.node_id: retailer,
        }
        self.routes = {
            route_sw.route_id: route_sw,
            route_wr.route_id: route_wr,
        }

    # ------------------------------------------------------------------
    # Simulation loop
    # ------------------------------------------------------------------
    def step_day(self, day: int) -> Dict[str, float]:
        """
        Advance the system by one day.
        Returns a small dictionary of key metrics for the day.
        """
        # 1. Shocks (no-op for Sprint 1 unless shock_injector attached)
        if self.shock_injector is not None:
            self.shock_injector.apply_daily_shocks(day=day, engine=self)

        # 2. Move in-transit inventory
        deliveries_today = 0.0
        for route in self.routes.values():
            deliveries_today += route.advance_day(day=day)

        # 3. Retailer demand realization
        total_sold = 0.0
        total_lost = 0.0
        for node in self.nodes.values():
            if isinstance(node, Retailer):
                node.step(day=day, rng=self.rng)
                total_sold += node.last_sold
                total_lost += node.last_lost_sales

        # 4. Warehouse (s, S) reordering logic
        for node in self.nodes.values():
            if isinstance(node, Warehouse):
                node.step(day=day)

        # 5. Supplier behavior (currently passive; orders are pulled by warehouses)

        # 6. Finance layer hook
        if self.ledger is not None:
            self.ledger.record_day(day=day, engine_state=self)

        return {
            "deliveries_today": deliveries_today,
            "sold_today": total_sold,
            "lost_sales_today": total_lost,
        }

    def run_single_path(self, days: Optional[int] = None) -> Dict[str, float]:
        days = days or self.time_horizon_days
        total_sold = 0.0
        total_lost = 0.0

        for day in range(1, days + 1):
            metrics = self.step_day(day=day)
            total_sold += metrics["sold_today"]
            total_lost += metrics["lost_sales_today"]

        summary = {
            "days_simulated": float(days),
            "total_units_sold": total_sold,
            "total_units_lost": total_lost,
        }

        if self.ledger is not None:
            pnl_summary = self.ledger.finalize_run()
            summary.update({f"pnl_{k}": float(v) for k, v in pnl_summary.items()})

        return summary

    # ------------------------------------------------------------------
    # Monte Carlo wrapper
    # ------------------------------------------------------------------
    def run_monte_carlo(self, num_paths: int = 1000, days: Optional[int] = None) -> Dict[str, object]:
        """
        Run many simulation paths and collect end-of-year P&L and basic stats.
        """
        from tqdm import trange  
        from finance_layer.ledger import FinancialLedger

        days = days or self.time_horizon_days
        pnl_results = np.zeros(num_paths, dtype=float)

        for i in trange(num_paths, desc="Monte Carlo"):
            # Rebuild network and ledger for each path, but DO NOT reset the RNG
            self.initialize_linear_chain()
            self.ledger = FinancialLedger()
            
            summary = self.run_single_path(days=days)
            pnl_results[i] = summary.get("pnl_net_profit", 0.0)

        return {
            "pnl_results": pnl_results,
        }