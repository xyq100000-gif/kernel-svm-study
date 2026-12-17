"""Run a fitted binary score with NumPy alone. No estimator objects or pickles."""
from dataclasses import dataclass

import numpy as np


def rbf(x, z, gamma):
    dist = (np.einsum("ij,ij->i", x, x)[:, None] +
            np.einsum("ij,ij->i", z, z)[None, :] - 2 * (x @ z.T))
    return np.exp(-gamma * np.maximum(dist, 0))


def fourier(x, frequencies):
    phase = x @ frequencies.T
    return np.concatenate((np.cos(phase), np.sin(phase)), axis=1) / np.sqrt(
        np.asarray(len(frequencies), dtype=x.dtype)
    )


@dataclass(frozen=True)
class Score:
    """A numerical payload plus a short method tag. Class 1 wins positive margins."""
    method: str
    mean: np.ndarray
    scale: np.ndarray
    basis: np.ndarray
    coef: np.ndarray
    params: np.ndarray

    def __post_init__(self):
        arrays = self.arrays()
        d = self.mean.size
        if self.method not in ("linear", "rbf", "fourier", "nystrom"):
            raise ValueError("Unknown score type")
        if self.mean.shape != (d,) or not d or self.scale.shape != (d,) or (self.scale <= 0).any():
            raise ValueError("Invalid input normalization")
        if self.basis.ndim != 2 or self.basis.shape[1] != d:
            raise ValueError("Invalid basis matrix")
        m = len(self.basis)
        if (self.method == "linear") != (m == 0):
            raise ValueError("Unexpected basis size")
        p = {"linear": d, "fourier": 2 * m}.get(self.method, m)
        if self.coef.shape != (p,) or self.params.shape != ((2,) if self.method in ("rbf", "nystrom") else (1,)):
            raise ValueError("Wrong coefficient or parameter shape")
        if len(self.params) == 2 and self.params[1] <= 0:
            raise ValueError("Invalid bandwidth")
        for a in arrays:
            if a.dtype not in (np.float32, np.float64) or a.dtype != self.coef.dtype or not np.isfinite(a).all():
                raise ValueError("Use finite floats of one precision")

    def arrays(self):
        return self.mean, self.scale, self.basis, self.coef, self.params

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.arrays())

    def cast(self, dtype):
        return Score(self.method, *(a.astype(dtype) for a in self.arrays()))

    def margin(self, x):
        x = np.asarray(x, dtype=self.coef.dtype)
        if x.ndim != 2 or x.shape[1] != self.mean.size or not np.isfinite(x).all():
            raise ValueError("One row per example, all features required and finite")
        z = (x - self.mean) / self.scale
        if self.method == "fourier":
            z = fourier(z, self.basis)
        elif self.method != "linear":
            z = rbf(z, self.basis, self.params[1])
        return z @ self.coef + self.params[0]

    def save(self, path):
        with open(path, "xb") as f:
            np.savez(f, method=self.method, mean=self.mean, scale=self.scale,
                     basis=self.basis, coef=self.coef, params=self.params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(str(f["method"].item()), *(f[n] for n in ("mean", "scale", "basis", "coef", "params")))

