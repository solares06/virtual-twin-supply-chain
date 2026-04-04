from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol


class RouteLike(Protocol):
    def ship(self, quantity: float, day: int) -> None: ...


@dataclass
class NetworkNode:
    """
    Base class for all network nodes (supplier, warehouse, retailer).
    """

    node_id: str
    location: str
    inventory_level: float = 0.0
    inventory_capacity: float = float("inf")
    cash_balance: float = 0.0
    daily_operating_cost: float = 0.0

    def receive_goods(self, quantity: float, day: int) -> None:
        """
        Increase inventory when goods arrive, respecting capacity.
        """
        if quantity <= 0:
            return
        new_inventory = self.inventory_level + quantity
        if new_inventory > self.inventory_capacity:
            # Clip to capacity; excess is effectively lost for now.
            self.inventory_level = self.inventory_capacity
        else:
            self.inventory_level = new_inventory

    def process_demand(self, demand: float, day: int) -> tuple[float, float]:
        """
        Satisfy demand from available inventory.
        Returns (sold_qty, lost_sales_qty).
        """
        if demand <= 0:
            return 0.0, 0.0
        sold = min(self.inventory_level, demand)
        lost = max(demand - sold, 0.0)
        self.inventory_level -= sold
        return sold, lost

    def calculate_daily_cost(self, day: int) -> float:
        """
        Base daily operating cost (does not include holding or other costs).
        """
        return self.daily_operating_cost

    def step(self, day: int) -> None:
        """
        Hook for per-day behavior (implemented by subclasses).
        """
        return


@dataclass
class Supplier(NetworkNode):
    """
    Supplier node with effectively infinite supply.
    """

    production_lead_time_days: int = 1

    def place_order(self, quantity: float, day: int, route: RouteLike) -> bool:
        if quantity <= 0:
            return False
        return route.ship(quantity=quantity, day=day)


@dataclass
class Warehouse(NetworkNode):
    """Warehouse with (s, S) inventory control policy."""
    reorder_point_s: float = 0.0
    order_up_to_S: float = 0.0
    upstream_supplier: Optional[Supplier] = None
    upstream_route: Optional[RouteLike] = None
    expected_inbound: float = 0.0

    def receive_goods(self, quantity: float, day: int) -> None:
        """Decrement expected pipeline when physical goods arrive."""
        super().receive_goods(quantity, day)
        if quantity > 0:
            self.expected_inbound = max(0.0, self.expected_inbound - quantity)

    def register_inbound(self, quantity: float) -> None:
        if quantity > 0:
            self.expected_inbound += quantity

    def step(self, day: int) -> None:
        if self.upstream_supplier is None or self.upstream_route is None:
            return

        projected_inventory = self.inventory_level + self.expected_inbound
        if projected_inventory < self.reorder_point_s:
            target_order = max(self.order_up_to_S - projected_inventory, 0.0)
            if target_order > 0:
                shipment_successful = self.upstream_supplier.place_order(
                    quantity=target_order,
                    day=day,
                    route=self.upstream_route,
                )
                if shipment_successful:
                    self.register_inbound(target_order)


@dataclass
class Retailer(NetworkNode):
    """Retailer facing stochastic external demand."""
    daily_demand_mean: float = 100.0
    lost_sales_penalty_per_unit: float = 0.0
    last_sold: float = field(default=0.0, init=False)
    last_lost_sales: float = field(default=0.0, init=False)
    
    # New relationships for pulling inventory
    upstream_node: Optional[NetworkNode] = None
    upstream_route: Optional[RouteLike] = None
    order_up_to: float = 300.0
    expected_inbound: float = 0.0

    def receive_goods(self, quantity: float, day: int) -> None:
        """Decrement expected pipeline when physical goods arrive."""
        super().receive_goods(quantity, day)
        if quantity > 0:
            self.expected_inbound = max(0.0, self.expected_inbound - quantity)

    def sample_demand(self, day: int, rng) -> float:
        import numpy as np
        demand = rng.normal(loc=self.daily_demand_mean, scale=max(self.daily_demand_mean ** 0.5, 1.0))
        return float(max(demand, 0.0))

    def step(self, day: int, rng) -> None:
        demand = self.sample_demand(day=day, rng=rng)
        sold, lost = self.process_demand(demand=demand, day=day)
        self.last_sold = sold
        self.last_lost_sales = lost
        
        # Order from Warehouse
        if self.upstream_node is not None and self.upstream_route is not None:
            projected = self.inventory_level + self.expected_inbound
            order_qty = max(self.order_up_to - projected, 0.0)
            
            if order_qty > 0:
                sold_to_retailer, _ = self.upstream_node.process_demand(order_qty, day)
                if sold_to_retailer > 0:
                    success = self.upstream_route.ship(sold_to_retailer, day)
                    if success:
                        self.expected_inbound += sold_to_retailer