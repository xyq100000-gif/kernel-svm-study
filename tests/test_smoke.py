from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.kernels import compute_kernel
from src.models import KernelExpansionSVMEstimator, LinearSVMEstimator, RFFLinearSVMEstimator
from src.utils import ensure_pm1, set_seed



def test_linear_kernel_diagonal_matches_dot_product():
    set_seed(0)
    X = np.random.randn(10, 3).astype(np.float32)
    K = compute_kernel(X, X, kernel="linear")
    assert K.shape == (10, 10)
    assert np.allclose(K.numpy(), X @ X.T)



def test_rbf_diagonal_is_one():
    set_seed(0)
    X = np.random.randn(8, 2).astype(np.float32)
    K = compute_kernel(X, X, kernel="rbf", gamma=0.5)
    assert np.allclose(np.diag(K.numpy()), np.ones(8), atol=1e-6)



def test_linear_and_kernel_models_run():
    set_seed(0)
    X, y = make_moons(n_samples=150, noise=0.2, random_state=0)
    y = ensure_pm1(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    linear = LinearSVMEstimator(C=1.0, num_steps=15, lbfgs_max_iter=40).fit(X_train, y_train)
    kernel = KernelExpansionSVMEstimator(kernel="rbf", C=1.0, gamma=1.0, num_steps=15, lbfgs_max_iter=40).fit(X_train, y_train)
    rff = RFFLinearSVMEstimator(n_components=200, gamma=1.0, C=1.0, random_state=0, max_iter=3000).fit(X_train, y_train)

    linear_acc = np.mean(linear.predict(X_test) == y_test)
    kernel_acc = np.mean(kernel.predict(X_test) == y_test)
    rff_acc = np.mean(rff.predict(X_test) == y_test)

    assert linear_acc >= 0.75
    assert kernel_acc >= 0.85
    assert rff_acc >= 0.80



def test_ensure_pm1_singleton_labels():
    assert np.array_equal(ensure_pm1(np.array([1, 1, 1])), np.array([1, 1, 1]))
    assert np.array_equal(ensure_pm1(np.array([0, 0, 0])), np.array([-1, -1, -1]))
    assert np.array_equal(ensure_pm1(np.array([-1, -1])), np.array([-1, -1]))
