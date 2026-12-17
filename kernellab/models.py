"""Match the C-SVC objective across bases. Compress the fitted decision function."""
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .portable import Score, fourier, rbf

NAMES = ("linear", "rbf", "fourier32", "fourier128", "fourier512",
         "nystrom16", "nystrom64", "nystrom128")
C_VALUES = (0.1, 1.0, 10.0)
WIDTHS = (0.25, 1.0, 4.0)


@dataclass(frozen=True)
class Fit:
    name: str
    multiplier: float
    cost: float
    validation: float
    score: Score
    train_gap: float


class Kernel:
    """Training set and kernel representation, shared across the C grid."""

    def __init__(self, x, name, multiplier, seed):
        if name not in NAMES:
            raise ValueError(name)
        self.norm = StandardScaler().fit(x)
        self.train = z = self.norm.transform(x)
        self.gamma = g = multiplier / z.shape[1]
        self.name = name
        if name == "linear":
            self.features = z
        elif name == "rbf":
            self.gram = rbf(z, z, g)
            return
        elif name.startswith("fourier"):
            m = int(name[7:]) // 2
            self.nodes = np.random.default_rng(seed).normal(0, np.sqrt(2 * g), size=(m, z.shape[1]))
            self.features = fourier(z, self.nodes)
        else:
            m = int(name[7:])
            if m > len(z):
                raise ValueError("Need more training rows for this landmark budget")
            self.nodes = z[np.random.default_rng(seed).permutation(len(z))[:m]]
            eig, vec = np.linalg.eigh(rbf(self.nodes, self.nodes, g))
            keep = eig > eig.max() * 1e-10
            self.whitener = vec[:, keep] / np.sqrt(eig[keep])
            self.features = rbf(z, self.nodes, g) @ self.whitener
        self.gram = self.features @ self.features.T

    def cross(self, x):
        """Uncompressed cross-kernel for validation and an independent margin check."""
        z = self.norm.transform(x)
        if self.name == "linear":
            return z @ self.train.T
        if self.name == "rbf":
            return rbf(z, self.train, self.gamma)
        if self.name.startswith("fourier"):
            f = fourier(z, self.nodes)
        else:
            f = rbf(z, self.nodes, self.gamma) @ self.whitener
        return f @ self.features.T

    def fit(self, y, cost):
        return SVC(kernel="precomputed", C=cost, tol=1e-4).fit(self.gram, y)

    def compress(self, svm):
        i = svm.support_
        a = svm.dual_coef_.ravel()
        b = svm.intercept_
        if self.name == "linear":
            kind, basis, weights = "linear", self.train[:0], self.train[i].T @ a
        elif self.name == "rbf":
            kind, basis, weights = "rbf", self.train[i], a
            b = np.r_[b, self.gamma]
        elif self.name.startswith("fourier"):
            kind, basis = "fourier", self.nodes
            weights = self.features[i].T @ a
        else:
            kind, basis = "nystrom", self.nodes
            weights = self.whitener @ (self.features[i].T @ a)
            b = np.r_[b, self.gamma]
        # Copy slices to avoid retaining an entire training array via a view.
        return Score(kind, self.norm.mean_, self.norm.scale_, basis.copy(), weights.copy(), b.copy())


def measures(y, pred):
    tn, fp, fn, tp = np.bincount(2 * y + np.asarray(pred, dtype=int), minlength=4).tolist()
    bal = (tp / (tp + fn) + tn / (tn + fp)) / 2
    return dict(ba=bal, accuracy=(tp + tn) / len(y), tn=tn, fp=fp, fn=fn, tp=tp)


def select_params(x, y, name, splits, seed):
    """Each split learns its own scale, landmarks and support vectors."""
    candidates = []
    for mult in ((0.,) if name == "linear" else WIDTHS):
        scores = {c: [] for c in C_VALUES}
        for j, (tr, va) in enumerate(splits):
            kernel = Kernel(x[tr], name, mult, seed + j + 1)
            cross = kernel.cross(x[va])
            for c in C_VALUES:
                guess = kernel.fit(y[tr], c).predict(cross)
                scores[c].append(measures(y[va], guess)["ba"])
        for c in C_VALUES:
            candidates.append((mult, c, float(np.mean(scores[c]))))
    return max(candidates, key=lambda t: t[2])


def refit(x, y, name, param, seed):
    mult, c, val = param
    kernel = Kernel(x, name, mult, seed)
    svm = kernel.fit(y, c)
    score = kernel.compress(svm)
    gap = np.max(np.abs(svm.decision_function(kernel.gram) - score.margin(x)))
    if gap > 1e-6:
        raise ArithmeticError(f"Failed to compress {name}. Margin gap {gap}")
    return Fit(name, mult, c, val, score, float(gap))


def fit_candidates(x, y, splits, seed):
    return [refit(x, y, name, select_params(x, y, name, splits, seed), seed) for name in NAMES]


def choose(fits, cap_kib, slack=0.0, bits=64):
    """Choose using training information alone. Break ties by size, score, then name."""
    if bits not in (32, 64) or slack < 0 or not np.isfinite(slack):
        raise ValueError("Invalid precision or slack")

    def size(f):
        return f.score.nbytes * bits // 64

    available = [f for f in fits if size(f) <= 1024 * cap_kib]
    if not available:
        raise ValueError("No model fits this budget")
    best = max(f.validation for f in available)
    near = [f for f in available if f.validation >= best - slack - 1e-12]
    return min(near, key=lambda f: (size(f), -f.validation, f.name))

