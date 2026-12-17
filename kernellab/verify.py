"""Reconstruct decisions from exported tables without using the policy function."""
import json
from statistics import mean, median

import numpy as np
from sklearn.datasets import load_digits

from .codec import unpack
from .data import TASKS, load
from .study import records


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    require(abs(float(a) - float(b)) <= 1e-8, f"Mismatch {a} vs {b}")


def check_score(row):
    a, b, c, d = [int(row[k]) for k in ("tn", "fp", "fn", "tp")]
    require(a + b + c + d == int(row["ntest"]), "Incomplete confusion matrix")
    close(.5 * (a / (a+b) + d / (c+d)), row["ba"])
    close((a+d) / (a+b+c+d), row["accuracy"])


def verify(folder):
    base = records(folder / "folds.csv")
    plans = records(folder / "policy.csv")
    reduced = records(folder / "compression.csv")
    transfer = records(folder / "transfer.csv")
    require((len(base), len(plans), len(reduced), len(transfer)) == (960, 162, 1800, 21), "Missing rows")
    for r in base + transfer:
        check_score(r)
    data = {}
    for r in base:
        data.setdefault((r["task"], r["bits"], r["repeat"], r["fold"]), []).append(r)
    for task in TASKS:
        x, _ = load(task)
        for rep in range(4):
            n = sum(int(data[(task, "64", str(rep), str(f))][0]["ntest"]) for f in range(5))
            require(n == len(x), "Missing a split")
    for p in plans:
        winners = []
        for (task, bits, _, _), block in data.items():
            if (task, bits) != (p["task"], p["bits"]):
                continue
            require(len(block) == 8, "Missing estimator")
            ok = [r for r in block if int(r["bytes"]) <= int(p["cap"])*1024]
            cut = max(float(r["inner"]) for r in ok) - float(p["slack"])
            win = sorted((r for r in ok if float(r["inner"]) >= cut - 1e-10),
                         key=lambda r: (int(r["bytes"]), -float(r["inner"]), r["name"]))[0]
            winners.append(win)
        close(mean(float(w["ba"]) for w in winners), p["ba"])
        close(median(int(w["bytes"]) for w in winners), p["median_bytes"])
        require(len(winners) == 20, "Missing decision")
    for r in reduced:
        require(float(r["bytes"]) <= int(r["cap"])*1024, "Packed model exceeded budget")
        require(float(r["min_ba"]) <= float(r["ba"]) <= float(r["max_ba"]), "Invalid range")
    demo = json.loads((folder / "demo.json").read_text())
    buf = bytes(demo["octets"])
    require(len(buf) == 4056, "Wrong deployed size")
    model = unpack(buf)
    x, digit = load_digits(return_X_y=True)
    y = digit % 2
    pred = model.margin(x) > 0
    # An independent squared-distance calculation in double precision.
    alt = []
    for block in np.array_split(x, 30):
        delta = ((block - model.mean) / model.scale)[:, None, :] - model.basis[None, :, :]
        alt.extend(np.exp(-np.sum(delta ** 2, axis=2) * model.params[1]) @ model.coef + model.params[0])
    require(np.array_equal(np.array(alt) > 0, pred), "Numerical label mismatch")
    for d in records(folder / "digits.csv"):
        mask = digit == int(d["digit"])
        close(np.sum((pred != y) & mask), d["compact_errors"])
    row = next(r for r in transfer if r["name"] == "greedy0_q8")
    require(int(row["fp"]) + int(row["fn"]) == int(np.sum(pred != y)), "Test count mismatch")
    print("Verified 162 policies, all packed budgets and 1,797 transfer labels.")


if __name__ == "__main__":
    from .data import ROOT
    verify(ROOT / "results")
