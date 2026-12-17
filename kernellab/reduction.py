"""A second experiment. Distil the tuned RBF margin into a hard coefficient budget."""
import numpy as np

from .codec import fits
from .portable import Score, rbf


def candidate_order(a, target, limit, method, seed):
    """Greedy orthogonal least squares or a uniform random ordering."""
    if method == "random":
        return np.random.default_rng(seed).permutation(a.shape[1])[:limit].tolist()
    if method != "greedy":
        raise ValueError(method)
    # Every column is a kernel centred on one teacher support vector.
    # q is unit length. Projecting it out updates all remaining candidates.
    residual = a.copy()
    order = []
    for _ in range(limit):
        norm2 = np.einsum("ij,ij->j", residual, residual)
        gain = np.divide(np.square(target @ residual), norm2,
                         out=np.zeros_like(norm2), where=norm2 > 1e-14)
        gain[order] = 0
        idx = int(gain.argmax())
        if gain[idx] <= 1e-14:
            break
        order.append(idx)
        q = residual[:, idx] / np.sqrt(norm2[idx])
        residual -= np.outer(q, q @ residual)
    return order


def reduced_scores(x, teacher, budgets, method, seed=0, formats=("f64",)):
    """Learn each prefix once and encode it separately. Fits use float64."""
    if teacher.method != "rbf":
        raise ValueError("Use an exact RBF teacher")
    d = x.shape[1]
    n = len(teacher.basis)
    grid = [(b, f, min(n, fits(d, b, f))) for b in sorted(set(budgets)) for f in formats]
    if not grid or min(m for _, _, m in grid) < 1:
        raise ValueError("At least one basis vector must fit")
    z = (x - teacher.mean) / teacher.scale
    design = rbf(z, teacher.basis, teacher.params[1])
    margin = design @ teacher.coef + teacher.params[0]
    y = margin - margin.mean()
    a = design - design.mean(axis=0)
    need = [m for _, _, m in grid if m < n]
    order = candidate_order(a, y, max(need, default=0), method, seed)
    for budget, fmt, m in grid:
        if m == n:
            yield budget, fmt, teacher
            continue
        idx = order[:m]
        if not idx:
            raise ValueError("A constant margin has no useful support vector")
        alpha = np.linalg.lstsq(a[:, idx], y, rcond=1e-10)[0]
        bias = margin.mean() - design[:, idx].mean(axis=0) @ alpha
        score = Score("rbf", teacher.mean, teacher.scale, teacher.basis[idx], alpha,
                      np.array([bias, teacher.params[1]]))
        yield budget, fmt, score
