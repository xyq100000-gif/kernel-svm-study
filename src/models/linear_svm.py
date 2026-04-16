from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..losses import hinge_loss, squared_hinge_loss
from ..utils import ensure_pm1, to_torch_float


class _LinearMarginModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim, 1))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return (X @ self.w + self.b).flatten()


@dataclass
class LinearSVMEstimator:
    C: float = 1.0
    num_steps: int = 20
    lbfgs_max_iter: int = 50
    squared: bool = True
    device: str = "cpu"

    def fit(self, X, y):
        X_t = to_torch_float(X, device=self.device)
        y_np = ensure_pm1(y)
        y_t = to_torch_float(y_np, device=self.device)

        self.model_ = _LinearMarginModel(X_t.shape[1]).to(self.device)
        optimizer = optim.LBFGS(
            self.model_.parameters(),
            lr=1.0,
            max_iter=self.lbfgs_max_iter,
            line_search_fn="strong_wolfe",
        )
        self.objective_history_ = []

        def closure():
            optimizer.zero_grad()
            scores = self.model_(X_t)
            margin_loss = squared_hinge_loss(scores, y_t) if self.squared else hinge_loss(scores, y_t)
            objective = 0.5 * torch.sum(self.model_.w ** 2) + self.C * margin_loss
            objective.backward()
            return objective

        for _ in range(self.num_steps):
            objective = optimizer.step(closure)
            self.objective_history_.append(float(objective.detach().cpu()))

        self.w_ = self.model_.w.detach().cpu().numpy().reshape(-1)
        self.b_ = float(self.model_.b.detach().cpu().item())
        self.n_features_in_ = X_t.shape[1]
        return self

    def decision_function(self, X) -> np.ndarray:
        X_t = to_torch_float(X, device=self.device)
        with torch.no_grad():
            scores = self.model_(X_t)
        return scores.detach().cpu().numpy().reshape(-1)

    def predict(self, X) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, 1, -1)
