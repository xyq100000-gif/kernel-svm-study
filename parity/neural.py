"""Small ReLU classifiers with an exact matched-width encoding control.

Only the caller supplies data. All optimisation takes place in float64.
Returned matrices have one output unit per row and are ready for the shared
packer. No rounding is done here.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.special import expit

EPOCHS = 110
BATCH = 128
L2 = 0.0002
HEADER = 16

Parameters = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
Variant = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]


def _integer(x, name, minimum):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(x)


def hidden_width(inputs: int, outputs: int, bits: int, budget: int) -> int:
    """Largest hidden width fitting the storage budget in bytes."""
    inputs = _integer(inputs, "inputs", 1)
    outputs = _integer(outputs, "outputs", 1)
    bits = _integer(bits, "bits", 1)
    budget = _integer(budget, "budget", 1)
    if outputs not in (1, 10) or bits not in (8, 32):
        raise ValueError("Expected one or ten outputs and 8-bit or 32-bit storage")
    # Each output requires a float32 bias and, for int8 only, a float32 scale.
    weight, overhead = (1, 8) if bits == 8 else (4, 4)
    fixed = HEADER + outputs * overhead
    per_hidden = weight * (inputs + outputs) + overhead
    width = (budget - fixed) // per_hidden
    if width < 1:
        raise ValueError("Budget cannot store one hidden unit")
    return width


def _initial(x, width, outputs, seed) -> Parameters:
    """Initialise the hidden biases from training pre-activations only."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    w = rng.standard_normal((d, width)) * np.sqrt(2 / d)
    v = rng.standard_normal((outputs, width)).T.copy() * np.sqrt(2 / width)
    z = x @ w
    b = 0.7 * z.std(axis=0) - z.mean(axis=0)
    return w, b, v, np.zeros(outputs)


def _gradients(x, targets, parameters) -> Parameters:
    """Gradient of mean cross-entropy plus half L2 times squared weight norms."""
    w, b, v, c = parameters
    hidden = np.maximum(x @ w + b, 0)
    residual = hidden @ v + c
    if c.size == 1:
        expit(residual, out=residual)
    else:
        residual -= residual.max(axis=1, keepdims=True)
        np.exp(residual, out=residual)
        residual /= residual.sum(axis=1, keepdims=True)
    residual -= targets
    residual /= len(x)
    upstream = (residual @ v.T) * (hidden > 0)
    return (
        x.T @ upstream + L2 * w,
        upstream.sum(axis=0),
        hidden.T @ residual + L2 * v,
        residual.sum(axis=0),
    )


def _fit(x, targets, width, seed) -> Parameters:
    params = _initial(x, width, targets.shape[1], seed)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    shuffle = np.random.default_rng(seed + 5)
    step = 0
    for epoch in range(EPOCHS):
        lr = 0.01 * (0.03 + 0.97 * np.cos(epoch * np.pi * 0.5 / EPOCHS) ** 2)
        perm = shuffle.permutation(len(x))
        for start in range(0, len(x), BATCH):
            idx = perm[start : start + BATCH]
            gradients = _gradients(x[idx], targets[idx], params)
            step += 1
            scale = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for p, g, m, u in zip(params, gradients, first, second, strict=True):
                m *= 0.9
                m += 0.1 * g
                u *= 0.999
                u += 0.001 * g * g
                p -= scale * m / (np.sqrt(u) + 1e-8)
    return params


def _export(params: Parameters, bits: int) -> Variant:
    w, b, v, c = params
    return w.T.copy(), b.copy(), v.T.copy(), c.copy(), bits


def fit_variants(x, digits, budget, seed=221) -> dict[str, Variant]:
    """Fit three networks and return four encodings under the same byte cap.

    x is already normalised to [0, 1]. Pass training rows only. The two
    narrow binary entries are independent copies of a single fit.
    """
    x, digits = np.asarray(x), np.asarray(digits)
    if (
        x.ndim != 2
        or 0 in x.shape
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError("Expected a nonempty feature matrix in [0, 1]")
    if (
        digits.shape != (len(x),)
        or digits.dtype.kind not in "iuf"
        or not np.isfinite(digits).all()
        or digits.min() < 0
        or digits.max() > 9
        or np.any(digits != np.floor(digits))
    ):
        raise ValueError("Expected one integer digit in [0, 9] per row")
    seed = _integer(seed, "seed", 0)
    x = np.ascontiguousarray(x, dtype=np.float64)
    digits = digits.astype(np.int64, copy=False)
    d = x.shape[1]
    narrow = hidden_width(d, 1, 32, budget)
    wide = hidden_width(d, 1, 8, budget)
    ten = hidden_width(d, 10, 8, budget)
    odd = (digits % 2).astype(np.float64)[:, None]
    binary = _fit(x, odd, narrow, seed)
    return {
        "mlp32": _export(binary, 32),
        "mlp8same": _export(binary, 8),
        "mlp8": _export(_fit(x, odd, wide, seed), 8),
        "digit8": _export(_fit(x, np.eye(10)[digits], ten, seed), 8),
    }
