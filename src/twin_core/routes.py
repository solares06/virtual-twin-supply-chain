from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .nodes import NetworkNode, Warehouse


StatusType = Literal["active", "blocked"]


@dataclass
class InTransitShipment:
    quantity: float
    eta_day: int


@dataclass
class TransitRoute:
    """
    Directed edge between two nodes that holds in-transit inventory.
    """

    route_id: str
    origin: NetworkNode
    destination: NetworkNode
    standard_lead_time_days: int
    transit_cost_per_unit: float = 0.0
    status: StatusType = "active"
    extra_delay_days: int = 0
    cost_multiplier: float = 1.0
    blocked_until_day: int | None = None
    in_transit_shipments: list[InTransitShipment] = field(default_factory=list)

    def current_lead_time(self) -> int:
        return max(self.standard_lead_time_days + self.extra_delay_days, 0)

    def ship(self, quantity: float, day: int) -> None:
        if quantity <= 0:
            return
        if self.status == "blocked" and self.blocked_until_day is not None and day < self.blocked_until_day:
            # Cannot ship while blocked.
            return
        eta = day + self.current_lead_time()
        self.in_transit_shipments.append(InTransitShipment(quantity=quantity, eta_day=eta))
        # If the destination is a warehouse, let it know about inbound.
        if isinstance(self.destination, Warehouse):
            self.destination.register_inbound(quantity)

    def advance_day(self, day: int) -> float:
        """
        Move shipments that have reached ETA to the destination.
        Returns the total quantity delivered on this route today.
        """
        delivered_total = 0.0
        remaining: list[InTransitShipment] = []
        for shipment in self.in_transit_shipments:
            if shipment.eta_day <= day:
                self.destination.receive_goods(shipment.quantity, day)
                delivered_total += shipment.quantity
            else:
                remaining.append(shipment)
        self.in_transit_shipments = remaining

        # If we were blocked and the block period has ended, reset status.
        if self.status == "blocked" and self.blocked_until_day is not None and day >= self.blocked_until_day:
            self.status = "active"
            self.extra_delay_days = 0
            self.cost_multiplier = 1.0
            self.blocked_until_day = None

        return delivered_total

    def apply_shock(
        self,
        extra_delay: int = 0,
        cost_multiplier: float = 1.0,
        blocked_days: int = 0,
        day: int | None = None,
    ) -> None:
        """
        Apply a temporary shock to the route. In Sprint 3 this will be driven
        by the ShockInjector, and later by the ML/Bayesian layer.
        """
        if blocked_days > 0 and day is not None:
            self.status = "blocked"
            self.blocked_until_day = day + blocked_days
        self.extra_delay_days = max(self.extra_delay_days + extra_delay, 0)
        self.cost_multiplier *= cost_multiplier

