"""Recreate the exploratory RBF screen on development fold zero only.

Run in the project root or place this file in scripts. Without --out, check
the recorded results. The two pilots predate the final acceptance guard.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import sys

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "parity" / "kernels.py").is_file():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold

from parity.kernels import (
    RIDGE,
    _ols_order,
    _pack,
    _profile,
    _quantize,
    _rbf,
    _ridge,
    fit_teacher,
)

SEED = 221
GEOMETRY = {"empirical": 0.0, "weak": 0.1, "joint": 1.0, "hilbert": math.inf}


def development_split(dataset):
    raw = np.loadtxt(ROOT / "data" / f"{dataset}.train.csv", delimiter=",", dtype=np.int64)
    x = np.ascontiguousarray(raw[:, :-1] / {"pen": 100, "optical": 16}[dataset])
    digits = raw[:, -1]
    if dataset == "pen":
        writer = np.loadtxt(ROOT / "data" / "pen.train.groups", dtype=int)
        tr, va = writer % 3 != 0, writer % 3 == 0
        groups = writer[tr]
    else:
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=3071)
        tr, va = next(folds.split(x, digits))
        groups = None
    return x[tr], digits[tr], x[va], digits[va] % 2, groups


def centroids(x, labels, slots):
    """Allocate one centre per class, then use the largest count per next slot."""
    counts = np.bincount(labels)
    assigned = np.ones(len(counts), dtype=int)
    while assigned.sum() < slots:
        assigned[np.argmax(counts / (assigned + 1))] += 1
    centres = []
    for j, count in enumerate(assigned):
        km = KMeans(n_clusters=count, n_init=1, random_state=SEED + j)
        centres.append(km.fit(x[labels == j]).cluster_centers_)
    return np.clip(np.vstack(centres), 0, 1)


def geometry_fit(z, x, target, teacher, penalty):
    """Profile the student with an extra squared teacher distance in the RKHS."""
    gamma = teacher._gamma
    sv, dual = teacher.support_vectors_, teacher.dual_coef_[0]
    empirical = math.isfinite(penalty)
    strength = penalty if empirical else 1.0
    if empirical:
        a = _rbf(x, z, gamma)
        offset = a.mean(axis=0)
        centered = a - offset
        gram = centered.T @ centered
        rhs = centered.T @ (target - target.mean())
    else:
        gram = np.zeros((len(z), len(z)))
        rhs = np.zeros(len(z))
    local = _rbf(z, z, gamma)
    projection = _rbf(z, sv, gamma) * dual
    gram += strength * local
    rhs += strength * projection.sum(axis=1)
    gram.flat[:: len(z) + 1] += RIDGE
    w = solve(gram, rhs, assume_a="pos", check_finite=False)
    cost = -0.5 * (w @ rhs)
    bias = None
    grad = 0
    if empirical:
        bias = target.mean() - offset @ w
        a *= (a @ w + bias - target)[:, None]
        grad = a.T @ x - a.sum(axis=0)[:, None] * z
    local *= w
    grad += strength * (
        local @ z - projection @ sv + (projection.sum(axis=1) - local.sum(axis=1))[:, None] * z
    )
    grad *= (2 * gamma * w)[:, None]
    return cost, grad, w, bias


def trial(z, x, target, teacher, mode, steps):
    """Quantise every final centre and then solve the same coefficient problem."""
    gamma = teacher._gamma
    penalty = GEOMETRY.get(mode, 0)

    def objective(vec):
        current = vec.reshape(z.shape)
        if penalty:
            loss, grad, _, _ = geometry_fit(current, x, target, teacher, penalty)
        else:
            loss, grad = _profile(current, x, target, gamma)
        return loss, grad.ravel()

    if mode != "fixed":
        solution = minimize(
            objective,
            z.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, 1)] * z.size,
            options={"maxiter": steps, "gtol": 1e-6, "ftol": 1e-11, "maxcor": 8},
        )
        z = solution.x.reshape(z.shape)
    z = _quantize(z)
    if penalty:
        _, _, weights, bias = geometry_fit(z, x, target, teacher, penalty)
        if bias is None:
            bias = target.mean() - _rbf(x, z, gamma).mean(axis=0) @ weights
    else:
        weights, bias = _ridge(x, z, gamma, target, RIDGE)
    return _pack(z, weights, bias, gamma)


def settings(stage):
    yield "uniform", "fixed", 0
    if stage == "pilot50":
        for origin in ("greedy", "digit"):
            for mode in ("fixed", "empirical", "joint", "hilbert"):
                yield origin, mode, 0
    else:
        for mode in ("fixed", "joint", "empirical", "weak", "hilbert"):
            yield "greedy", mode, 0
        yield "greedy", "joint", 0.25
        yield "greedy", "joint", 1
        yield "parity", "fixed", 0
        yield "parity", "joint", 0
        yield "digit", "joint", 0


def rows(dataset):
    x, digits, query, actual, groups = development_split(dataset)
    teacher = fit_teacher(x, digits, groups)
    gamma, sv = teacher._gamma, teacher.support_vectors_
    b, w = teacher.intercept_[0], teacher.dual_coef_[0]
    train_score = _rbf(x, sv, gamma) @ w + b
    held_score = _rbf(query, sv, gamma) @ w + b
    hard = np.mean(abs(train_score)) * (2 * (digits % 2) - 1)
    dictionary = _quantize(sv)
    order = _ols_order(
        _rbf(x, dictionary, gamma), train_score, min(len(sv), (4096 - 20) // (x.shape[1] + 4))
    )
    perm = np.random.default_rng(SEED).permutation(len(sv))
    for stage, steps, budgets in (
        ("pilot50", 50, (1024, 4096)),
        ("pilot100", 100, (1024, 2048, 4096)),
    ):
        for budget in budgets:
            h = min(len(sv), (budget - 20) // (x.shape[1] + 4))
            full = stage == "pilot100" and h == len(sv)
            starts = {
                "uniform": dictionary if full else dictionary[perm[:h]],
                "greedy": dictionary if full else dictionary[order[:h]],
                "parity": centroids(x, digits % 2, h),
                "digit": centroids(x, digits, h),
            }
            for init, mode, fraction in settings(stage):
                target = (1 - fraction) * train_score + fraction * hard
                z, weights, bias, g = trial(starts[init], x, target, teacher, mode, steps)
                forecast = _rbf(query, z, g) @ weights + bias
                fitted = _rbf(x, z, g) @ weights + bias
                yield {
                    "dataset": dataset,
                    "stage": stage,
                    "fold": 0,
                    "seed": SEED,
                    "budget": budget,
                    "initialisation": init,
                    "objective": mode,
                    "hard_share": fraction,
                    "max_steps": 0 if mode == "fixed" else steps,
                    "centres": len(z),
                    "bytes": 20 + (x.shape[1] + 4) * len(z),
                    "teacher_c": teacher.C,
                    "teacher_gamma": f"{gamma:.10g}",
                    "teacher_support": len(sv),
                    "training": len(x),
                    "validation": len(actual),
                    "training_errors": int(np.count_nonzero((fitted > 0) != digits % 2)),
                    "teacher_errors": int(np.count_nonzero((held_score > 0) != actual)),
                    "errors": int(np.count_nonzero((forecast > 0) != actual)),
                    "disagreements": int(np.count_nonzero((forecast > 0) != (held_score > 0))),
                    "margin_mse": f"{np.mean((forecast - held_score)**2):.10g}",
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Write to a new file instead of checking the recorded table"
    )
    args = parser.parse_args()
    records = [row for panel in ("optical", "pen") for row in rows(panel)]
    if len(records) != 102:
        raise ValueError("Unexpected size of the development screen")
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    else:
        with (ROOT / "results" / "kernel_screen.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            expected = list(csv.DictReader(handle))
        for i, (row, ref) in enumerate(zip(records, expected, strict=True), 1):
            for key, value in row.items():
                if key == "margin_mse":
                    if math.isclose(float(value), float(ref[key]), rel_tol=1e-6, abs_tol=1e-10):
                        continue
                if str(value) != ref[key]:
                    raise ValueError(f"Record {i} differs for {key}")
    print(f"Replayed {len(records)} development records on fold zero.")


if __name__ == "__main__":
    main()
