from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from twin_core.routes import TransitRoute
from .bnn_model import BNNShockModel


@dataclass
class RuleBasedShockInjector:
    """
    Rule-based shock injector used before full ML integration.

    Example: with small probability each day, block a route or add delay.
    """

    port_closure_prob_per_day: float = 0.02
    delay_days_if_shocked: int = 5
    cost_multiplier_if_shocked: float = 2.0
    blocked_days: int = 5
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def apply_daily_shocks(self, day: int, engine) -> None:
        """
        Potentially shock each route independently using simple Bernoulli draws.
        """
        for route in engine.routes.values():
            if not isinstance(route, TransitRoute):
                continue
            # If already blocked, let the route logic handle unblocking.
            if route.status == "blocked":
                continue

            if self.rng.random() < self.port_closure_prob_per_day:
                route.apply_shock(
                    extra_delay=self.delay_days_if_shocked,
                    cost_multiplier=self.cost_multiplier_if_shocked,
                    blocked_days=self.blocked_days,
                    day=day,
                )


@dataclass
class MLShockInjector:
    """
    Shock injector driven by a Bayesian-style neural network.

    For each day, macro features are mapped to a distribution over shock
    severity, which is then sampled and applied to selected routes.
    """

    bnn_model: BNNShockModel
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def macro_features_for_day(self, day: int, engine) -> np.ndarray:
        """
        Construct macro feature vector for a given day.
        In a full implementation this would combine FRED/Kaggle time series
        aligned to simulation time. For now, we use a simple placeholder
        feature set (scaled day + a dummy index).
        """
        # Placeholder: [scaled_day, 1.0]
        scaled_day = day / max(engine.time_horizon_days, 1)
        return np.array([scaled_day, 1.0], dtype=np.float32)

    def apply_daily_shocks(self, day: int, engine) -> None:
        features = self.macro_features_for_day(day, engine)
        # Example: interpret sampled value as extra delay in days (>=0).
        samples = self.bnn_model.sample_shock(features, n_samples=1)
        extra_delay = max(float(samples[0]), 0.0)

        for route in engine.routes.values():
            if not isinstance(route, TransitRoute):
                continue
            # Simple rule: apply delay and modest cost multiplier.
            route.apply_shock(
                extra_delay=int(round(extra_delay)),
                cost_multiplier=1.0 + min(extra_delay, 5.0) * 0.1,
                blocked_days=0,
                day=day,
            )


