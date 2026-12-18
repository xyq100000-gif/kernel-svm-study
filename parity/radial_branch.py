"""Numerical sign screening by eliminating monotone axes of a scaled RBF.

The model is evaluated on continuous clipped count boxes. An unresolved
row returns False, without a claim that any particular edit changes class.
"""

import numpy as np
from scipy.special import hyp1f1

GUARD = 1e-7


def _terms(model, low, high, sign):
    """Data for the positively rescaled signed score on the current box."""
    c, w, b = model.params
    mid = (low + high) / 2
    idx = np.flatnonzero(high > low)
    r = (high[idx] - low[idx]) / 2
    gamma = model.gamma
    delta = c - mid
    k = sign * w * np.exp(-gamma * np.sum(delta**2, axis=1))
    b = sign * b
    g = 2 * gamma * delta[:, idx]
    shift = np.abs(k) @ g / (np.abs(k).sum() + abs(b) + 1e-30)
    return idx, r, g - shift, shift, k, b


def _quadratic(constant, linear, Q):
    """Bound a batch of quadratic minorants on the unit cube."""
    d = linear.shape[1]
    Q = 0.5 * (Q + Q.transpose(0, 2, 1))
    idx = np.arange(d)
    # Subtracting the diagonal residual leaves a positive semidefinite
    # diagonally dominant matrix. Minimise the remaining terms separately.
    diagonal = Q[:, idx, idx]
    residual = diagonal + np.abs(diagonal) - np.sum(np.abs(Q), axis=2)
    point = np.where(linear > 0.0, -1.0, 1.0)
    convex = residual > 0
    point[convex] = np.clip(-0.5 * linear[convex] / residual[convex], -1.0, 1.0)
    separated = constant + np.sum(point * (linear + residual * point), axis=1)
    eig = np.linalg.eigvalsh(Q)
    shift = np.minimum(eig[:, 0] - 1e-11 * (1 + np.abs(eig).max(axis=1)), 0.0)
    Q[:, idx, idx] -= shift[:, None]
    np.linalg.cholesky(Q)
    # Subtract a nonpositive eigenvalue to obtain a convex quadratic. The
    # original contribution of shift * ||z||^2 is at least shift * d.
    step = 2 * (eig[:, -1] - shift) + 1e-14
    for _ in range(8):
        slope = 2 * (Q @ point[:, :, None])[:, :, 0] + linear
        point = np.clip(point - slope / step[:, None], -1.0, 1.0)
    value = (Q @ point[:, :, None])[:, :, 0]
    tangent = (
        constant
        + shift * d
        - np.sum(point * value, axis=1)
        - np.sum(np.abs(linear + 2 * value), axis=1)
    )
    return np.maximum(separated, tangent)


def _lower(gamma, terms, derivative=False):
    """Bound either the score or an oriented partial derivative per axis."""
    idx, r, g, shift, k, b = terms
    if not len(idx):
        return np.array([k.sum() + b])
    A = g * r
    a = shift * r
    diag = gamma * r * r
    rho = np.abs(A).sum(axis=1)
    span = np.abs(a).sum()
    bound = span + diag.sum()
    if derivative:
        direction = np.where(k @ g - b * shift >= 0, 1.0, -1.0)
        weights = g.T * k * direction[:, None]
        bias = -b * shift * direction
    else:
        weights = k[None, :]
        bias = np.array([b])
    # beta(t) = integral_0^1 (1-s) exp(s*t) ds = hyp1f1(1,3,t)/2.
    # The sign of each weight chooses the safe end of its exponent interval.
    beta_minus = 0.5 * hyp1f1(1.0, 3.0, -rho)
    beta_plus = 0.5 * hyp1f1(1.0, 3.0, rho)
    weighted = weights * np.where(weights < 0, beta_plus, beta_minus)
    Q = (A.T * weighted[:, None, :]) @ A
    constant = weights.sum(axis=1) + bias
    linear = weights @ A - bias[:, None] * a
    axes = np.arange(len(idx))
    # For q = sum(diag*z^2)-a.z, weighted Cauchy gives
    # q^2 <= bound*(sum(diag*z^2) + (a.z)^2/span), omitting the final term at zero span.
    scale = np.minimum(bias, 0.0) * (0.5 * hyp1f1(1.0, 3.0, bound)) * bound
    Q[:, axes, axes] += bias[:, None] * diag
    if derivative:
        Q[:, axes, axes] += scale[:, None] * diag
    else:
        # Replacing sum(diag*z^2) by its maximum before the spectral shift
        # avoids charging a wide axis's curvature to all the narrow axes.
        constant += scale * diag.sum()
    if span > 0:
        Q += (scale / span)[:, None, None] * np.outer(a, a)
    if derivative:
        # The additional term is 2*gamma*b*direction[j]*r[j]*z[j]*exp(q).
        # Keep its linear part and bound the residual in absolute value.
        linear[axes, axes] += 2 * gamma * b * direction * r
        constant -= 2 * gamma * abs(b) * r * np.expm1(bound)
    if not all(np.isfinite(x).all() for x in (constant, linear, Q)):
        raise FloatingPointError("Non-finite envelope")
    return _quadratic(constant, linear, Q)


def _face(model, low, high, sign):
    """Shrink only when the derivative sign holds over the entire current box."""
    while True:
        terms = _terms(model, low, high, sign)
        idx, r, g, shift, k, b = terms
        if _lower(model.gamma, terms)[0] > GUARD:
            return True, None
        if not len(idx) or k.sum() + b <= GUARD:
            return False, None
        direction = np.where(k @ g - b * shift >= 0, 1.0, -1.0)
        monotone = _lower(model.gamma, terms, derivative=True) > GUARD
        if not monotone.any():
            # The gradient chooses a split only. It never accepts a box.
            sensitivity = np.abs(k @ (g + shift)) * r
            return False, idx[np.argmax(sensitivity)]
        lower = idx[monotone & (direction > 0)]
        upper = idx[monotone & (direction < 0)]
        high[lower] = low[lower]
        low[upper] = high[upper]


def _one(model, row, sign, limit):
    maximum = model.maximum
    low = np.maximum(0.0, row - 1) / maximum
    high = np.minimum(maximum, row + 1) / maximum
    stack = [(low, high)]
    nodes = 0
    while stack and nodes < limit:
        lo, hi = stack.pop()
        nodes += 1
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                passed, j = _face(model, lo, hi, sign)
        except (FloatingPointError, np.linalg.LinAlgError):
            return False, nodes
        if passed:
            continue
        if j is None:
            return False, nodes
        half = (lo[j] + hi[j]) / 2
        if not lo[j] < half < hi[j]:
            return False, nodes
        left, right = hi.copy(), lo.copy()
        left[j] = right[j] = half
        stack.extend(((lo, left), (right, hi)))
    return not stack, nodes


def radial_check(model, raw, labels, node_limit=128, return_nodes=False):
    """Recheck clipped one-count boxes for a binary RBF.

    labels has shape (n,) and contains original decision signs +1 and -1.
    The screen uses float64 with margins, without directed rounding.
    """
    if model.kind != 3 or model.outputs != 1:
        raise ValueError("Expected a binary RBF model")
    raw = np.asarray(raw)
    labels = np.asarray(labels)
    if raw.ndim != 2 or labels.shape != (len(raw),) or not np.isin(labels, (-1, 1)).all():
        raise ValueError("Expected one sign per input")
    if (
        isinstance(node_limit, bool)
        or not isinstance(node_limit, (int, np.integer))
        or node_limit < 1
    ):
        raise ValueError("Expected a positive integer node limit")
    model.scores(raw)
    ok = np.zeros(len(raw), dtype=bool)
    counts = np.zeros(len(raw), dtype=int)
    # Restrict this numerical screen to the scale of the fitted tasks.
    # Extreme exponents can lose midpoint terms before rescaling.
    _, weights, bias = model.params
    if model.gamma * raw.shape[1] > 64 or np.abs(weights).sum() + abs(bias) > 1024:
        return (ok, counts) if return_nodes else ok
    for i, row in enumerate(raw.astype(np.float64)):
        ok[i], counts[i] = _one(model, row, int(labels[i]), node_limit)
    return (ok, counts) if return_nodes else ok
