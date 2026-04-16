from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio
from sklearn.datasets import load_breast_cancer, make_circles, make_moons

from .utils import ensure_pm1


def make_spiral(n_points_per_class: int = 150, noise: float = 0.2, random_state: int = 0):
    rng = np.random.default_rng(random_state)
    r = np.linspace(1.0, 2.0 * np.pi, n_points_per_class)
    x1 = np.stack([np.sin(2.0 * r) * r, np.cos(2.0 * r) * r], axis=1)
    x2 = np.stack([np.sin(2.0 * r + np.pi) * r, np.cos(2.0 * r + np.pi) * r], axis=1)
    X = np.concatenate([x1, x2], axis=0)
    y = np.concatenate([np.ones(n_points_per_class), -np.ones(n_points_per_class)], axis=0)
    X = X + rng.normal(0.0, noise, size=X.shape)
    return X.astype(np.float32), y.astype(np.int64)


def get_synthetic_datasets(random_state: int = 0):
    moons_X, moons_y = make_moons(n_samples=400, noise=0.25, random_state=random_state)
    circles_X, circles_y = make_circles(n_samples=400, noise=0.08, factor=0.4, random_state=random_state)
    spiral_X, spiral_y = make_spiral(n_points_per_class=200, noise=0.18, random_state=random_state)
    return {
        "moons": (moons_X.astype(np.float32), ensure_pm1(moons_y)),
        "circles": (circles_X.astype(np.float32), ensure_pm1(circles_y)),
        "spiral": (spiral_X.astype(np.float32), ensure_pm1(spiral_y)),
    }


def load_ionosphere_mat(mat_path: str | Path):
    mat = sio.loadmat(mat_path)
    X_train = mat["xTr"].T.astype(np.float32)
    X_test = mat["xTe"].T.astype(np.float32)
    y_train = ensure_pm1(mat["yTr"].reshape(-1))
    y_test = ensure_pm1(mat["yTe"].reshape(-1))
    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)
    return X, y


def load_real_datasets(ionosphere_mat_path: str | Path):
    bc = load_breast_cancer()
    breast_X = bc.data.astype(np.float32)
    breast_y = ensure_pm1(bc.target)
    ion_X, ion_y = load_ionosphere_mat(ionosphere_mat_path)
    return {
        "ionosphere": (ion_X, ion_y),
        "breast_cancer": (breast_X, breast_y),
    }
