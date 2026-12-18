"""RBF teachers and compact students on bounded, pre-scaled inputs."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC


def _inputs(x, digits):
    x = np.ascontiguousarray(x, dtype=np.float64)
    digits = np.asarray(digits)
    if x.ndim != 2 or min(x.shape) == 0 or digits.shape != (len(x),):
        raise ValueError("Expected one digit per feature row")
    if digits.dtype.kind not in "iu" or np.any((digits < 0) | (digits > 9)):
        raise ValueError("Expected digits from zero through nine")
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Inputs must be finite and scaled to the unit interval")
    return x, digits


def _rbf(x, z, gamma):
    """Return exp(-gamma ||x-z||^2), using rows as examples."""
    distance = x @ z.T
    distance *= -2.0
    distance += np.einsum("ij,ij->i", x, x)[:, None]
    distance += np.einsum("ij,ij->i", z, z)
    np.maximum(distance, 0, out=distance)
    distance *= -gamma
    return np.exp(distance, out=distance)


def _exact(x, digits, c, scale):
    trace = np.var(x, axis=0).sum()
    if trace <= 0:
        raise ValueError("Training inputs must vary")
    gamma = float(np.float32(scale / trace))
    return SVC(C=c, gamma=gamma, kernel="rbf", tol=1e-4).fit(x, digits % 2)


def fit_teacher(x, digits, groups=None):
    """Learn a binary SVC with a separate, training-only choice of C and width."""
    x, digits = _inputs(x, digits)
    present, counts = np.unique(digits, return_counts=True)
    if counts.min() < 3 or len(set(present % 2)) != 2:
        raise ValueError("Need both parities with at least three rows per present digit")
    if groups is None:
        split = StratifiedKFold(n_splits=3, shuffle=True, random_state=221)
        folds = list(split.split(x, digits))
    else:
        groups = np.asarray(groups)
        if groups.shape != digits.shape or len(np.unique(groups)) < 3:
            raise ValueError("Need one writer group per row and at least three groups")
        folds = list(GroupKFold(n_splits=3).split(x, digits, groups))
        if any(len(np.unique(digits[a] % 2)) < 2 for a, _ in folds):
            raise ValueError("Each inner training fold needs both parities")
    scores = {}
    for c in (2, 10, 50):
        for scale in (0.5, 1.0, 2.0):
            correct = 0
            for a, b in folds:
                svm = _exact(x[a], digits[a], c, scale)
                pred = svm.predict(x[b])
                correct += int(np.count_nonzero(pred == digits[b] % 2))
            scores[c, scale] = correct
    c, scale = max(scores, key=scores.__getitem__)
    svm = _exact(x, digits, c, scale)
    svm.selection_counts_ = scores
    svm.scale_multiplier_ = scale
    return svm


def _quantize(z):
    return np.rint(z * 255) / 255


def _ols_order(features, target, count):
    """Greedily add the kernel column explaining the most residual sum of squares."""
    a = features - features.mean(axis=0)
    gram = a.T @ a
    target_cov = a.T @ (target - target.mean())
    norm2 = np.diag(gram).copy()
    q = np.zeros((len(gram), count))
    order = []
    for j in range(count):
        gains = np.divide(target_cov**2, norm2, out=np.zeros_like(norm2), where=norm2 > 1e-12)
        gains[order] = 0
        idx = int(np.argmax(gains))
        if gains[idx] <= 1e-14:
            break
        length = np.sqrt(norm2[idx])
        direction = (gram[:, idx] - q[:, :j] @ q[idx, :j]) / length
        q[:, j] = direction
        norm2 -= direction**2
        target_cov -= direction * (target_cov[idx] / length)
        order.append(idx)
    return order


def _ridge(x, z, gamma, target, ridge=1e-6):
    a = _rbf(x, z, gamma)
    offset = a.mean(axis=0)
    a -= offset
    rhs = a.T @ (target - target.mean())
    gram = a.T @ a
    gram.flat[:: len(z) + 1] += ridge
    weights = solve(gram, rhs, assume_a="pos", check_finite=False)
    bias = target.mean() - offset @ weights
    return weights, bias


def _pack(z, weights, bias, gamma):
    return z, weights.astype(np.float32), float(np.float32(bias)), float(np.float32(gamma))


def direct_teacher(teacher):
    """Encode every support vector directly, without re-estimating any coefficient."""
    z = np.asarray(teacher.support_vectors_, dtype=float)
    w = np.asarray(teacher.dual_coef_, dtype=float)
    if z.ndim != 2 or w.shape != (1, len(z)) or not len(z):
        raise ValueError("Expected a binary RBF teacher")
    if not np.isfinite(z).all() or np.any((z < 0) | (z > 1)):
        raise ValueError("Expected support vectors in the unit interval")
    return _pack(_quantize(z), w[0], teacher.intercept_[0], teacher._gamma)


RIDGE = 1e-6
STEPS = 100


def _profile(z, x, target, gamma):
    """Eliminate the linear coefficients and return the value and centre gradient."""
    a = _rbf(x, z, gamma)
    offset = a.mean(axis=0)
    centered = a - offset
    rhs = centered.T @ (target - target.mean())
    gram = centered.T @ centered
    gram.flat[:: len(z) + 1] += RIDGE
    w = solve(gram, rhs, assume_a="pos", check_finite=False)
    # Half the profiled ridge loss, omitting the constant target sum of squares.
    value = -0.5 * (w @ rhs)
    b = target.mean() - offset @ w
    a *= (a @ w + b - target)[:, None]
    grad = a.T @ x - a.sum(axis=0)[:, None] * z
    grad *= (2 * gamma * w)[:, None]
    return value, grad


def _refine(z, x, target, gamma):
    """Continuous box-constrained fit. Quantise only at the outer boundary."""

    def objective(vec):
        value, gradient = _profile(vec.reshape(z.shape), x, target, gamma)
        return value, gradient.ravel()

    result = minimize(
        objective,
        z.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, 1)] * z.size,
        options={"maxiter": STEPS, "gtol": 1e-6, "ftol": 1e-11, "maxcor": 8},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ArithmeticError("The centre fit produced nonfinite values")
    return _quantize(result.x.reshape(z.shape))


def _estimand(x, model, target):
    """Unnormalised training loss of the *encoded* student."""
    z, w, b, gamma = model
    weights = w.astype(float)
    residual = _rbf(x, z, gamma) @ weights + b - target
    return residual @ residual + RIDGE * (weights @ weights)


def fit_variants(x, digits, teacher, budget, seed=221):
    """Fit matched students with random, greedily selected and movable centres.

    Return a mapping to (quantised centres, coefficients, intercept, gamma).
    The seed affects only uniform sampling. Each support-vector dictionary is
    shared, with no duplicate padding when the full dictionary already fits.
    """
    x, _ = _inputs(x, digits)
    if isinstance(budget, bool) or not isinstance(budget, Integral):
        raise ValueError("Budget must be an integer number of bytes")
    slots = (int(budget) - 20) // (x.shape[1] + 4)
    if slots < 1:
        raise ValueError("The byte budget cannot hold even one centre")
    sv = teacher.support_vectors_
    if sv.shape[1] != x.shape[1]:
        raise ValueError("Teacher and student widths differ")
    dictionary, _, _, gamma = direct_teacher(teacher)
    target = _rbf(x, sv, teacher._gamma) @ teacher.dual_coef_[0] + teacher.intercept_[0]

    def refit(z):
        w, b = _ridge(x, z, gamma, target, RIDGE)
        return _pack(z, w, b, gamma)

    if slots >= len(sv):
        z = dictionary
        uniform = greedy = refit(z)
    else:
        perm = np.random.default_rng(seed).permutation(len(sv))
        uniform = refit(dictionary[perm[:slots]])
        order = _ols_order(_rbf(x, dictionary, gamma), target, slots)
        if len(order) < slots:
            # Degenerate columns may explain no further residual variation.
            unused = sorted(set(range(len(sv))) - set(order))
            order.extend(unused[: slots - len(order)])
        z = dictionary[order]
        greedy = refit(z)
    refined = refit(_refine(z, x, target, gamma))
    if _estimand(x, refined, target) >= _estimand(x, greedy, target):
        refined = greedy
    return {"uniform": uniform, "greedy": greedy, "refined": refined}
