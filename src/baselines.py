from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .utils import ensure_pm1


@dataclass
class LogisticBaseline:
    C: float = 1.0
    random_state: int = 0

    def fit(self, X, y):
        self.model_ = LogisticRegression(C=self.C, max_iter=2000, random_state=self.random_state)
        self.model_.fit(X, np.where(ensure_pm1(y) > 0, 1, 0))
        return self

    def predict(self, X):
        pred01 = self.model_.predict(X)
        return np.where(pred01 > 0, 1, -1)


@dataclass
class ExactRBFSVMBaseline:
    C: float = 1.0
    gamma: float = 1.0

    def fit(self, X, y):
        self.model_ = SVC(C=self.C, gamma=self.gamma, kernel="rbf")
        self.model_.fit(X, ensure_pm1(y))
        return self

    def predict(self, X):
        return self.model_.predict(X)


@dataclass
class MLPBaseline:
    hidden_layer_sizes: tuple[int, ...] = (32,)
    alpha: float = 1e-4
    random_state: int = 0

    def fit(self, X, y):
        self.model_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            activation="relu",
            max_iter=2000,
            early_stopping=True,
            random_state=self.random_state,
        )
        self.model_.fit(X, np.where(ensure_pm1(y) > 0, 1, 0))
        return self

    def predict(self, X):
        pred01 = self.model_.predict(X)
        return np.where(pred01 > 0, 1, -1)
