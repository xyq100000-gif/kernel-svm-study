"""Axis perturbations and conservative score bounds around raw inputs."""

import numpy as np
from scipy.special import logsumexp
from .codec import require


def _affine(w, b, x, spread):
    y = x @ w.T + b
    r = spread @ np.abs(w.T)
    return y - r, y + r


def _neural_bounds(model, x, spread):
    """Propagate intervals and affine ReLU relaxations, retaining the tighter endpoint."""
    (w, b), (v, c) = model.params
    l, u = _affine(w, b, x, spread)
    y = np.maximum(0, l)
    z = np.maximum(0, u)
    initial = _affine(v, c, (z + y) / 2, (z - y) / 2)
    moved = u > l
    active = l >= 0
    upper_slope = np.divide(z - y, u - l, out=active.astype(float), where=moved)
    upper_offset = y - upper_slope * l
    lower_slope = np.where(active | ((l < 0) & (l + u >= 0) & (u > 0)), 1.0, 0.0)
    lows, highs = [], []
    for j, vec in enumerate(v):
        for lower, rows in ((True, lows), (False, highs)):
            upper = vec < 0 if lower else vec >= 0
            slope = vec * np.where(upper, upper_slope, lower_slope)
            bias = c[j] + (upper_offset * np.where(upper, vec, 0.0)).sum(axis=1) + slope @ b
            plane = slope @ w
            at_centre = bias + (plane * x).sum(axis=1)
            radius = (np.abs(plane) * spread).sum(axis=1)
            rows.append(at_centre - radius if lower else at_centre + radius)
    lo = np.maximum(initial[0], np.stack(lows, axis=1))
    hi = np.minimum(initial[1], np.stack(highs, axis=1))
    if model.outputs == 1:
        return lo[:, 0], hi[:, 0]
    return (
        logsumexp(lo[:, 1::2], axis=1) - logsumexp(hi[:, ::2], axis=1),
        logsumexp(hi[:, 1::2], axis=1) - logsumexp(lo[:, ::2], axis=1),
    )


def _radial_bounds(model, x, spread):
    """Intersect per-kernel intervals with a joint, separable quadratic envelope."""
    centres, w, b = model.params
    gamma = model.gamma
    shape = (len(x), len(centres))
    near = np.zeros(shape)
    far = np.zeros(shape)
    centre_sq = np.zeros(shape)
    for j in range(x.shape[1]):
        gap = np.abs(x[:, j, None] - centres[:, j])
        radius = spread[:, j, None]
        near += np.maximum(gap - radius, 0) ** 2
        far += (gap + radius) ** 2
        centre_sq += gap**2
    k0 = np.exp(-gamma * centre_sq)
    left = np.exp(-gamma * far)
    right = np.exp(-gamma * near)
    a = -gamma * k0
    slope = np.divide(left - right, far - near, out=a.copy(), where=far > near)
    intercept = right + slope * (centre_sq - near)
    results = []
    for lower in (True, False):
        use_secant = w < 0 if lower else w >= 0
        independent = b + np.sum(w * np.where(use_secant, right, left), axis=1)
        p = w * np.where(use_secant, slope, a)
        const = b + (w * np.where(use_secant, intercept, k0)).sum(axis=1)
        quadratic = p.sum(axis=1, keepdims=True)
        linear = 2 * (quadratic * x - p @ centres)
        vertex = np.divide(
            -linear, 2 * quadratic, out=np.zeros_like(linear), where=quadratic != 0
        )
        vertex = np.clip(vertex, -spread, spread)
        end_low = quadratic * spread**2 - linear * spread
        end_high = quadratic * spread**2 + linear * spread
        inner = quadratic * vertex**2 + linear * vertex
        extreme = np.minimum if lower else np.maximum
        joint = const + extreme(extreme(end_low, end_high), inner).sum(axis=1)
        results.append((np.maximum if lower else np.minimum)(joint, independent))
    return tuple(results)


def bounds(model, raw, radius=1):
    """Score bounds under simultaneous changes, clipped to the physical feature box.

    These are analytic bounds evaluated in float64. Screening uses a numerical
    guard, not directed rounding or a formal floating-point verification.
    """
    require(isinstance(radius, int) and radius >= 0, "Input radius")
    centre = model.scores(raw)
    a = raw.astype(float)
    lo = np.maximum(0, a - radius) / model.maximum
    hi = np.minimum(model.maximum, a + radius) / model.maximum
    x = (hi + lo) / 2
    spread = (hi - lo) / 2
    if model.kind == 1:
        u, v = _affine(*model.params[0], x, spread)
        u, v = u[:, 0], v[:, 0]
    elif model.kind == 2:
        u, v = _neural_bounds(model, x, spread)
    else:
        u, v = _radial_bounds(model, x, spread)
    require(
        np.all((u <= centre + 1e-8) & (centre <= v + 1e-8)), "Original score outside bounds"
    )
    return u, v


def axis_flip(model, raw, limit=4):
    """Smallest single-bin integer edit up to limit that changes the decision."""
    value = model.scores(raw)
    distance = np.full(len(raw), limit + 1, dtype=int)
    for step in range(1, limit + 1):
        todo = np.flatnonzero(distance > limit)
        if not len(todo):
            break
        d = model.d
        for pos in range(0, len(todo), 64):
            idx = todo[pos : pos + 64]
            x = raw[idx].astype(int)
            edits = (step * np.eye(d, dtype=int))[None, :, :]
            cases = np.concatenate([x[:, None, :] + edits, x[:, None, :] - edits], axis=1)
            batch = np.clip(cases, 0, model.maximum).astype(np.uint8)
            y = model.scores(batch.reshape(-1, d)).reshape(len(idx), 2 * d)
            changed = np.any((y > 0) != (value[idx, None] > 0), axis=1)
            distance[idx[changed]] = step
    return distance
