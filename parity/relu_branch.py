"""Post-evaluation box check for a binary, one-hidden-layer ReLU.

A linear program proposes slopes. Every pruned branch must also pass an
integer check of a global affine lower bound on the real-valued model.
"""

import numpy as np
from scipy.optimize import linprog


def _scaled(parameters):
    """Represent decoded PAR3 weights exactly with one power-of-two denominator."""
    denominator = max(
        2**44, max(float(x).as_integer_ratio()[1] for a in parameters for x in a.flat)
    )

    def exact(value):
        numerator, scale = float(value).as_integer_ratio()
        return numerator * (denominator // scale)

    integers = [
        np.array([exact(x) for x in a.flat], dtype=object).reshape(a.shape) for a in parameters
    ]
    return denominator, integers


def _one(model, row, sign, integer, limit):
    (w, b), (last, bias) = model.params
    v = sign * last[0]
    D = 2 * int(model.maximum)
    low = np.maximum(0, row.astype(int) - 1)
    high = np.minimum(model.maximum, row.astype(int) + 1)
    # In z in [-1,1]^d, preactivation i equals centre[i] + basis[i] @ z.
    centre = w @ ((low + high) / D) + b
    basis = w * ((high - low) / D)
    spread = np.abs(basis).sum(axis=1)
    l, u = centre - spread, centre + spread
    uncertain = (l < 0) & (u > 0)
    positive = np.flatnonzero(uncertain & (v > 0))
    negative = uncertain & (v < 0)
    root = np.where(l >= 0, v, 0.0)
    root[negative] = v[negative] * u[negative] / (u[negative] - l[negative])
    penalty = np.minimum(-root * l, (v - root) * u)
    penalty[v >= 0] = 0.0
    system = np.column_stack([basis[positive], -np.eye(len(positive))])
    region = [(-1.0, 1.0)] * len(row) + [(0.0, None)] * len(positive)
    U, (iw, ib, iv, ic) = integer
    # Object arrays here hold arbitrary-precision Python integers. The exact
    # preactivations have denominator U*D, and the score denominator U*U*D.
    exact_mid = iw @ (low + high).astype(object) + ib * D
    exact_basis = iw * (high - low).astype(object)
    exact_rad = np.abs(exact_basis).sum(axis=1)
    exact_lo, exact_hi = exact_mid - exact_rad, exact_mid + exact_rad
    out = sign * iv[0]

    def certified(slopes, branch):
        # Positive units admit any slope between 0 and the outgoing weight.
        # Negative free units use the smaller endpoint intercept. For a split
        # unit the child's 0 or v_i q_i affine term is exact by construction.
        p = np.array([round(float(t) * U) for t in slopes], dtype=object)
        p = np.minimum(np.maximum(p, np.minimum(out, 0)), np.maximum(out, 0))
        p[branch < 0] = 0
        p[branch > 0] = out[branch > 0]
        lower = int(sign * ic[0]) * U * D + p @ exact_mid - np.abs(p @ exact_basis).sum()
        free = (out < 0) & (branch == 0)
        offsets = np.minimum(-p * exact_lo, (out - p) * exact_hi)
        lower += offsets[free].sum()
        # Strictly above the same 1e-7 sign guard used in the split check.
        return int(lower) * 10_000_000 > U * U * D

    # Branch codes represent the full hinge (0), zero (-1) or the line (+1).
    stack = [(root, np.zeros(len(v), dtype=np.int8))]
    nodes = 0
    while stack and nodes < limit:
        s, branch = stack.pop()
        nodes += 1
        if certified(s, branch):
            continue
        # Minimise positive hinges and the affine lower envelope of all other units.
        s[positive] = 0.0
        linear = s @ basis
        if positive.size:
            lp = linprog(
                np.r_[linear, v[positive]],
                A_ub=system,
                b_ub=-centre[positive],
                bounds=region,
                method="highs-ds",
            )
            if (
                not lp.success
                or not np.all(np.isfinite(lp.ineqlin.marginals))
                or not np.all(np.isfinite(lp.x))
            ):
                return False, nodes
            s[positive] = np.clip(-lp.ineqlin.marginals, 0, v[positive])
            point = np.clip(lp.x[: len(row)], -1.0, 1.0)
            if certified(s, branch):
                continue
        else:
            point = -np.sign(linear)
        pre = centre + basis @ point
        if sign * bias[0] + v @ np.maximum(pre, 0.0) <= 1e-7:
            return False, nodes
        free = negative & (branch == 0)
        if not np.any(free):
            return False, nodes
        gap = np.minimum(v * pre, 0.0) - s * pre - penalty
        i = int(np.argmax(np.where(free, gap, -np.inf)))
        # For v_i<0, v_i ReLU(q_i) = min(0, v_i q_i). Cover both affine terms.
        for code, value in ((-1, 0.0), (1, v[i])):
            mask = branch.copy()
            mask[i] = code
            child = s.copy()
            child[i] = value
            stack.append((child, mask))
    return not stack, nodes


def relu_check(model, raw, labels, node_limit=2048, return_nodes=False):
    """Screen continuous one-unit boxes using signs of the original predictions.

    Supply +1 for odd or -1 for even. An unresolved row returns False.
    The guarantee concerns the exact real function of the decoded weights,
    without a guarantee for every hardware or floating-point evaluation.
    """
    if model.kind != 2 or model.outputs != 1:
        raise ValueError("Expected a binary ReLU model")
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
    (w, b), (v, c) = model.params
    integer = _scaled((w, b, v, c))
    ok = np.zeros(len(raw), dtype=bool)
    counts = np.zeros(len(raw), dtype=int)
    for j, row in enumerate(raw):
        ok[j], counts[j] = _one(model, row, int(labels[j]), integer, node_limit)
    return (ok, counts) if return_nodes else ok
