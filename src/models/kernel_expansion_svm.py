from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..kernels import compute_kernel
from ..losses import squared_hinge_loss
from ..utils import ensure_pm1, to_torch_float


class _KernelExpansionModel(nn.Module):
    def __init__(self, n_train: int):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(n_train))
        self.b = nn.Parameter(torch.zeros(1))


@dataclass
class KernelExpansionSVMEstimator:
    kernel: str = "rbf"
    C: float = 1.0
    gamma: float | None = 1.0
    degree: int = 3
    coef0: float = 1.0
    num_steps: int = 20
    lbfgs_max_iter: int = 50
    device: str = "cpu"

    def fit(self, X, y):
        X_t = to_torch_float(X, device=self.device)
        y_np = ensure_pm1(y)
        y_t = to_torch_float(y_np, device=self.device)

        self.X_train_ = X_t.detach().cpu().numpy()
        self.y_train_ = y_np
        self.model_ = _KernelExpansionModel(X_t.shape[0]).to(self.device)
        K = compute_kernel(
            X_t,
            X_t,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
            device=self.device,
        )
        optimizer = optim.LBFGS(
            self.model_.parameters(),
            lr=1.0,
            max_iter=self.lbfgs_max_iter,
            line_search_fn="strong_wolfe",
        )
        self.objective_history_ = []

        def closure():
            optimizer.zero_grad()
            scores = K @ self.model_.beta + self.model_.b
            regularizer = 0.5 * (self.model_.beta @ K @ self.model_.beta)
            margin_loss = squared_hinge_loss(scores, y_t, reduction="sum")
            objective = regularizer + self.C * margin_loss
            objective.backward()
            return objective

        for _ in range(self.num_steps):
            objective = optimizer.step(closure)
            self.objective_history_.append(float(objective.detach().cpu()))

        with torch.no_grad():
            train_scores = K @ self.model_.beta + self.model_.b
            margins = y_t * train_scores
            self.train_margin_violation_fraction_ = float((margins < 1.0).float().mean().cpu())

        self.beta_ = self.model_.beta.detach().cpu().numpy().copy()
        self.b_ = float(self.model_.b.detach().cpu().item())
        return self

    def decision_function(self, X) -> np.ndarray:
        X_t = to_torch_float(X, device=self.device)
        X_train_t = to_torch_float(self.X_train_, device=self.device)
        K = compute_kernel(
            X_t,
            X_train_t,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
            device=self.device,
        )
        with torch.no_grad():
            beta = self.model_.beta.detach()
            b = self.model_.b.detach()
            scores = K @ beta + b
        return scores.detach().cpu().numpy().reshape(-1)

    def predict(self, X) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, 1, -1)
