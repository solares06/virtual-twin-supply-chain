from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import torch
from torch import nn


class SimpleBNN(nn.Module):
    """
    Lightweight Bayesian-style neural net using dropout as a proxy for uncertainty.
    It outputs mean and log-variance for a Gaussian/log-normal shock variable.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class BNNShockModel:
    """
    Wrapper for a trained Bayesian neural net that maps macro features
    to distributions over shock severity (e.g., delay days, cost multipliers).
    """

    model_path: Path
    scaler_path: Optional[Path] = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.device_torch = torch.device(self.device)
        self.model: Optional[SimpleBNN] = None
        self.scaler = None

    def load(self) -> None:
        """
        Load model weights and optional feature scaler.
        """
        state = torch.load(self.model_path, map_location=self.device_torch)
        input_dim = state.get("input_dim", None)
        if input_dim is None:
            raise ValueError("Model state must contain 'input_dim'.")
        self.model = SimpleBNN(input_dim=input_dim)
        self.model.load_state_dict(state["state_dict"])
        self.model.to(self.device_torch)
        self.model.eval()

        if self.scaler_path is not None and self.scaler_path.exists():
            self.scaler = joblib.load(self.scaler_path)

    def _ensure_loaded(self) -> None:
        if self.model is None:
            self.load()

    def predict_distribution(self, features: np.ndarray, n_samples: int = 10) -> dict:
        """
        For a given feature vector, sample from the approximate predictive
        distribution using Monte Carlo dropout.
        """
        self._ensure_loaded()
        assert self.model is not None

        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        x_t = torch.from_numpy(x).to(self.device_torch)

        self.model.train()  # enable dropout for sampling
        outputs = []
        with torch.no_grad():
            for _ in range(n_samples):
                out = self.model(x_t)
                outputs.append(out.cpu().numpy())
        self.model.eval()

        outputs_arr = np.stack(outputs, axis=0).squeeze(1)  # (n_samples, 2)
        mean_mu = outputs_arr[:, 0].mean()
        mean_log_var = outputs_arr[:, 1].mean()

        return {
            "mu": float(mean_mu),
            "log_var": float(mean_log_var),
            "samples": outputs_arr,
        }

    def sample_shock(self, features: np.ndarray, n_samples: int = 1) -> np.ndarray:
        """
        Sample concrete shock magnitudes (e.g., delay days) from the predictive
        Gaussian distribution characterized by mean and variance.
        """
        dist_params = self.predict_distribution(features, n_samples=max(n_samples, 10))
        mu = dist_params["mu"]
        sigma = float(np.exp(0.5 * dist_params["log_var"]))
        return np.random.normal(loc=mu, scale=sigma, size=n_samples)

