"""Post-evaluation radial sign bounds for the optical box diagnostic."""

import numpy as np
from .codec import require, decode
from .robust import bounds, _neural_bounds
from .evaluate import locked, RESULTS
from .metrics import unpack, save
from .data import load


def beta(z):
    """Coefficient in exp(z) = 1 + z + beta(z) z^2, extended continuously to zero."""
    z = np.asarray(z, dtype=float)
    b = 0.5 + z * (1 / 6 + z * (1 / 24 + z / 120))
    b = np.array(b, copy=True)
    np.divide(np.expm1(z) - z, z * z, out=b, where=np.abs(z) > 1e-4)
    return b


def radial_lower(model, x, labels, radius=1, anchor="weighted", region=None):
    """Lower bound after multiplying the selected signed score by a positive function.

    The input is a batch of optical integer features. labels are the signs (-1 or +1)
    whose stability we want to establish. The magnitudes are not original margins.
    """
    require(model.kind == 3 and x.ndim == 2 and len(labels) == len(x), "Radial batches only")
    require(
        np.asarray(labels).shape == (len(x),) and np.isin(labels, [-1, 1]).all(),
        "Expected one sign per row",
    )
    labels = np.asarray(labels)
    c, w, b = model.params
    gamma = model.gamma
    # The diagnostic is specific to the scale of the fitted tasks. Very narrow
    # kernels can underflow at the midpoint and overflow at the endpoints.
    if gamma * x.shape[1] > 64 or np.abs(w).sum() + abs(b) > 1024:
        return np.full(len(x), -np.inf)
    a = x.astype(float)
    if region is None:
        lo = np.maximum(0, a - radius) / model.maximum
        hi = np.minimum(model.maximum, a + radius) / model.maximum
    else:
        lo, hi = (v / model.maximum for v in region)
    require(
        lo.shape == hi.shape == x.shape and np.all((0 <= lo) & (lo <= hi) & (hi <= 1)),
        "Invalid sub-box",
    )
    mid = (lo + hi) / 2
    r = (hi - lo) / 2
    # k_i exp(g_i d - gamma ||d||^2) for displacement d from the clipped midpoint.
    offsets = c[None, :, :] - mid[:, None, :]
    k = w * np.exp(-gamma * (offsets**2).sum(axis=2))
    g = 2 * gamma * offsets
    if anchor == "weighted":
        shift = (g * np.abs(k)[:, :, None]).sum(axis=1) / (
            np.abs(k).sum(axis=1, keepdims=True) + abs(b) + 1e-30
        )
    elif anchor == "zero":
        shift = np.zeros_like(mid)
    else:
        raise ValueError("Unknown radial anchor")
    # Multiply by exp(gamma ||d||² - shift d). Bound bias separately.
    g -= shift[:, None, :]
    k *= labels[:, None]
    bias = labels * b
    t = (np.abs(g) * r[:, None, :]).sum(axis=2)
    weights = k * beta(np.where(k < 0, t, -t))
    quadratic = (g.transpose(0, 2, 1) * weights[:, None, :]) @ g
    linear = (k[:, None, :] @ g)[:, 0, :] - bias[:, None] * shift
    # For a negative intercept, use an upper bound on exp(q) with
    # q = gamma ||d||² - shift d. Bound the residual q² by the box maximum.
    t0 = gamma * (r * r).sum(axis=1)
    span = (np.abs(shift) * r).sum(axis=1)
    max_q = t0 + span
    # Weighted Cauchy inequality gives q² <= (span+t0) * ((shift d)²/span + t0).
    scale = np.minimum(bias, 0) * beta(max_q) * max_q
    constant = k.sum(axis=1) + bias + scale * t0
    ratio = np.divide(scale, span, out=np.zeros_like(span), where=span > 0)
    quadratic += ratio[:, None, None] * shift[:, :, None] * shift[:, None, :]
    idx = np.arange(x.shape[1])
    quadratic[:, idx, idx] += bias[:, None] * gamma
    # Two lower bounds. One uses a diagonally dominant residual in scaled coordinates.
    # The second uses the supporting plane of a convex quadratic minorant.
    Q = quadratic * r[:, None, :] * r[:, :, None]
    v = linear * r
    diag = Q[:, idx, idx].copy()
    rows = np.abs(Q).sum(axis=2) - np.abs(diag)
    slack = diag - rows
    trial = np.where(
        slack > 0, np.clip(-v / (2 * np.where(slack > 0, slack, 1)), -1, 1), -np.sign(v)
    )
    trial = np.where((v == 0) & (slack <= 0), 1, trial)
    first = constant + (v * trial + slack * trial**2).sum(axis=1)
    eig = np.linalg.eigvalsh(Q)
    lam = np.minimum(eig[:, 0] - 1e-11, 0)
    H = Q.copy()
    H[:, idx, idx] -= lam[:, None]
    # Minimise the convex surrogate approximately. Any tangent is still a lower bound.
    L = 2 * (eig[:, -1] - lam) + 1e-14
    at = trial
    for i in range(15):
        grad = 2 * (H @ at[:, :, None])[:, :, 0] + v
        at = np.clip(at - grad / L[:, None], -1, 1)
    h = (H @ at[:, :, None])[:, :, 0]
    second = constant + lam * x.shape[1] - (at * h).sum(axis=1) - np.abs(2 * h + v).sum(axis=1)
    lower = np.maximum(first, second)
    return np.where(np.isfinite(lower), lower, -np.inf)


def split_check(model, raw, labels, depth=16):
    """Cover an unresolved continuous box with successive pairs of closed sub-boxes."""
    low = np.maximum(0, raw.astype(float) - 1)
    high = np.minimum(model.maximum, raw.astype(float) + 1)
    origin = np.arange(len(raw))
    deferred = np.zeros(len(raw), dtype=bool)
    for _ in range(depth):
        if not len(origin):
            break
        mid = (low + high) / 2
        deriv = gradient(model, mid)
        column = np.argmax(np.abs(deriv) * (high - low), axis=1)
        q = np.arange(len(origin))
        left, right = high.copy(), low.copy()
        left[q, column] = right[q, column] = mid[q, column]
        low, high = np.vstack([low, right]), np.vstack([left, high])
        origin = np.tile(origin, 2)
        pieces = []
        for start in range(0, len(origin), 64):
            k = slice(start, start + 64)
            sign = labels[origin[k]]
            if model.kind == 3:
                result = radial_lower(model, raw[origin[k]], sign, region=(low[k], high[k]))
            else:
                x = (low[k] + high[k]) / (2 * model.maximum)
                spread = (high[k] - low[k]) / (2 * model.maximum)
                l, u = _neural_bounds(model, x, spread)
                result = np.where(sign > 0, l, -u)
            pieces.append(result)
        v = np.concatenate(pieces)
        pending = ~(np.isfinite(v) & (v > 1e-7))
        origin, low, high = origin[pending], low[pending], high[pending]
        # Preserve the unknown label if a split leaves too many boxes for one image.
        deferred |= np.bincount(origin, minlength=len(raw)) > 64
        keep = ~deferred[origin]
        origin, low, high = origin[keep], low[keep], high[keep]
    return ~(deferred | np.isin(np.arange(len(raw)), origin))


def gradient(model, raw):
    """Gradient in normalised input units. Only its sign is used."""
    x = raw.astype(float) / model.maximum
    if model.kind == 3:
        c, w, _ = model.params
        sq = (x * x).sum(axis=1, keepdims=True) + (c * c).sum(axis=1) - 2 * x @ c.T
        with np.errstate(under="ignore"):
            terms = w * np.exp(-model.gamma * np.maximum(sq, 0))
        return 2 * model.gamma * (terms @ c - terms.sum(axis=1, keepdims=True) * x)
    require(model.kind == 2 and model.outputs == 1, "Expected one output unit")
    (w, b), (v, _) = model.params
    return ((x @ w.T + b > 0) * v) @ w


def witness(model, raw):
    """Construct a discrete witness. A failed search is never a stability declaration."""
    signs = np.where(model.scores(raw) > 0, 1.0, -1.0)
    lo = np.maximum(raw.astype(int) - 1, 0)
    hi = np.minimum(raw.astype(int) + 1, model.maximum)
    best = raw.copy()
    for start in (raw, lo, hi):
        at = start.copy()
        for _ in range(7):
            corner = np.where(signs[:, None] * gradient(model, at) < 0, hi, lo)
            improve = signs * model.scores(corner) < signs * model.scores(best)
            best[improve] = corner[improve]
            at = corner
    # Polish by evaluating the actual integer endpoints along each coordinate.
    for sequence in (range(raw.shape[1]), range(raw.shape[1] - 1, -1, -1)):
        score = signs * model.scores(best)
        for j in sequence:
            for goal in (lo, hi):
                trial = best.copy()
                trial[:, j] = goal[:, j]
                value = signs * model.scores(trial)
                use = value < score
                best[use, j] = trial[use, j]
                score[use] = value[use]
    require(
        np.abs(best.astype(int) - raw.astype(int)).max() <= 1, "Perturbation exceeds one count"
    )
    changed = (model.scores(raw) > 0) != (model.scores(best) > 0)
    return best, changed


def analyse(model, x):
    lo, hi = bounds(model, x)
    base = np.isfinite(lo) & np.isfinite(hi) & ((lo > 1e-8) | (hi < -1e-8))
    better = base.copy()
    if model.kind == 3:
        labels = np.where(model.scores(x) > 0, 1.0, -1.0)
        for block in range(0, len(x), 64):
            k = slice(block, block + 64)
            for anchor in ("weighted", "zero"):
                z = radial_lower(model, x[k], labels[k], anchor=anchor)
                better[k] |= np.isfinite(z) & (z > 1e-7)
    # Search all rows independently, including those judged stable.
    candidate, flipped = witness(model, x)
    labels = np.where(model.scores(x) > 0, 1.0, -1.0)
    unsolved = np.flatnonzero(~(flipped | better))
    before = int(better.sum())
    if len(unsolved):
        better[unsolved] = split_check(model, x[unsolved], labels[unsolved])
    require(not np.any(better & flipped), "Witness contradicts numerical enclosure")
    return base, before, better, flipped, candidate


def diagnostic(directory, output):
    items = locked(directory)[0]
    t = load("optical", "test")
    rows = []
    examples = []
    for name in ("greedy", "refined", "mlp8"):
        (entry,) = [
            r
            for r in items
            if r["dataset"] == "optical"
            and r["budget"] == 4096
            and r["seed"] == 221
            and r["method"] == name
        ]
        model = decode(unpack(entry))
        base, before, known, changed, edits = analyse(model, t.raw)
        split_count = int(known.sum())
        if name == "mlp8":
            from .relu_branch import relu_check

            sign = np.where(model.scores(t.raw) > 0, 1, -1)
            # Audit every row independently of the witness and float64 screens.
            verified = relu_check(model, t.raw, sign, node_limit=2048)
            require(not np.any(verified & changed), "Conflicting ReLU checks")
            known = verified
        else:
            from .radial_branch import radial_check

            sign = np.where(model.scores(t.raw) > 0, 1, -1)
            # Revisit the whole box from scratch, even for rows with a witness.
            verified = radial_check(model, t.raw, sign)
            require(not np.any(verified & changed), "Conflicting radial checks")
            known = verified
        correct = (model.scores(t.raw) > 0) == t.y
        rows.append(
            dict(
                method=name,
                n=len(t.y),
                initial=int(base.sum()),
                joint=before,
                split=split_count,
                stable=int(known.sum()),
                witness=int(changed.sum()),
                unresolved=int((~(known | changed)).sum()),
                correct=int(correct.sum()),
                stable_correct=int((correct & known).sum()),
                broken_correct=int((correct & changed).sum()),
            )
        )
        for j in np.flatnonzero(changed):
            # Input order is zero-based and refers only to the public optical test file.
            delta = edits[j].astype(int) - t.raw[j].astype(int)
            examples.append(
                dict(
                    method=name,
                    row=int(j),
                    digit=int(t.digits[j]),
                    initial_correct=int(correct[j]),
                    touched=int(np.count_nonzero(delta)),
                    example="".join("0123456789ABCDEFG"[int(i)] for i in edits[j]),
                )
            )
    save(output / "box.csv", rows)
    save(output / "witnesses.csv", examples)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    diagnostic(RESULTS, args.out)
