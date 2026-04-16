from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.svm import LinearSVC

from ..utils import to_numpy


@dataclass
class RandomFourierFeatures:
    n_components: int = 500
    gamma: float = 1.0
    random_state: int = 0
    weight_scale_: float = field(init=False, default=np.nan)

    def fit(self, X, y=None):
        X_np = to_numpy(X)
        rng = np.random.default_rng(self.random_state)
        n_features = X_np.shape[1]
        self.weight_scale_ = float(np.sqrt(2.0 * self.gamma))
        self.W_ = rng.normal(0.0, self.weight_scale_, size=(n_features, self.n_components)).astype(np.float32)
        self.b_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_components).astype(np.float32)
        return self

    def transform(self, X) -> np.ndarray:
        X_np = to_numpy(X).astype(np.float32)
        projection = X_np @ self.W_ + self.b_
        return (np.sqrt(2.0 / self.n_components) * np.cos(projection)).astype(np.float32)

    def fit_transform(self, X, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)


@dataclass
class RFFLinearSVMEstimator:
    n_components: int = 500
    gamma: float = 1.0
    C: float = 1.0
    random_state: int = 0
    max_iter: int = 5000

    def fit(self, X, y):
        self.rff_ = RandomFourierFeatures(
            n_components=self.n_components,
            gamma=self.gamma,
            random_state=self.random_state,
        )
        Z = self.rff_.fit_transform(X)
        self.linear_svm_ = LinearSVC(C=self.C, dual="auto", max_iter=self.max_iter, random_state=self.random_state)
        self.linear_svm_.fit(Z, y)
        return self

    def decision_function(self, X) -> np.ndarray:
        Z = self.rff_.transform(X)
        return self.linear_svm_.decision_function(Z)

    def predict(self, X) -> np.ndarray:
        Z = self.rff_.transform(X)
        return self.linear_svm_.predict(Z)
