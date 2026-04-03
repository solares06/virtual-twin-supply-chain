from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

from twin_core.nodes import Warehouse, Retailer, Supplier, NetworkNode
from twin_core.routes import TransitRoute


@dataclass
class FinancialLedger:
    """
    Tracks daily financial flows and end-of-horizon P&L.
    """

    unit_sell_price: float = 10.0
    unit_purchase_cost: float = 5.0
    holding_cost_rate_per_unit_per_day: float = 0.01
    stockout_penalty_per_unit: float = 2.0
    cash_balance_start: float = 0.0

    daily_records: List[Dict[str, float]] = field(default_factory=list)
    cash_balance: float = field(init=False)

    def __post_init__(self) -> None:
        self.cash_balance = self.cash_balance_start

    def record_day(self, day: int, engine_state) -> None:
        """
        Compute and store daily revenue, costs, and cash balance.
        """
        revenue = 0.0
        stockout_penalty = 0.0
        holding_cost = 0.0
        transit_cost = 0.0
        operating_cost = 0.0

        # Nodes: sales, holding, operating
        for node in engine_state.nodes.values():
            if isinstance(node, Retailer):
                sold = getattr(node, "last_sold", 0.0)
                lost = getattr(node, "last_lost_sales", 0.0)
                revenue += sold * self.unit_sell_price
                stockout_penalty += lost * self.stockout_penalty_per_unit
            if isinstance(node, (Warehouse, Supplier, Retailer, NetworkNode)):
                holding_cost += node.inventory_level * self.holding_cost_rate_per_unit_per_day
                operating_cost += node.calculate_daily_cost(day)

        # Routes: per-unit transit cost for deliveries today
        for route in engine_state.routes.values():
            if isinstance(route, TransitRoute):
                # Calculate the cost of shipments that physically arrived today
                for shipment in route.in_transit_shipments:
                    if shipment.eta_day == day:
                        # Apply the cost multiplier caused by macro-shocks
                        transit_cost += shipment.quantity * route.transit_cost_per_unit * route.cost_multiplier

        total_costs = holding_cost + stockout_penalty + operating_cost + transit_cost
        profit_today = revenue - total_costs
        self.cash_balance += profit_today

        self.daily_records.append(
            {
                "day": float(day),
                "revenue": float(revenue),
                "holding_cost": float(holding_cost),
                "stockout_penalty": float(stockout_penalty),
                "operating_cost": float(operating_cost),
                "transit_cost": float(transit_cost),
                "profit": float(profit_today),
                "cash_balance": float(self.cash_balance),
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.daily_records)

    def finalize_run(self) -> Dict[str, float]:
        """
        Summarize P&L at the end of a simulation path.
        """
        if not self.daily_records:
            return {
                "total_revenue": 0.0,
                "total_costs": 0.0,
                "net_profit": 0.0,
                "ending_cash_balance": self.cash_balance_start,
                "average_working_capital": 0.0,
            }

        df = self.to_dataframe()
        total_revenue = float(df["revenue"].sum())
        total_costs = float(df[["holding_cost", "stockout_penalty", "operating_cost", "transit_cost"]].sum(axis=1).sum())
        net_profit = float(df["profit"].sum())
        ending_cash = float(df["cash_balance"].iloc[-1])

        # Simple proxy for working capital: inventory value at purchase cost
        # averaged over time. For now, approximate using holding_costs / rate / days.
        total_holding_cost = float(df["holding_cost"].sum())
        days = df["day"].nunique()
        avg_inventory_units = total_holding_cost / (self.holding_cost_rate_per_unit_per_day * max(days, 1))
        average_working_capital = avg_inventory_units * self.unit_purchase_cost

        return {
            "total_revenue": total_revenue,
            "total_costs": total_costs,
            "net_profit": net_profit,
            "ending_cash_balance": ending_cash,
            "average_working_capital": float(average_working_capital),
        }

