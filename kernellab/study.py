"""Outer evaluation, resource policies, and variation across random maps."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .data import TASKS, folds, load
from .models import NAMES, choose, fit_candidates, measures, refit

REPEATS = 4
CAPS = (1, 4, 8, 16, 20, 32, 48, 64, 96)
SLACKS = (0., .01, .02)
DRAWS = 12


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in r.items()})


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def policies(fits):
    for bits in (64, 32):
        for budget in CAPS:
            for slack in SLACKS:
                best = choose(fits, budget, slack, bits)
                yield bits, budget, slack, best.name


def outer(x, y):
    for rep in range(REPEATS):
        for fold, (tr, te) in enumerate(folds(x, y, 5, 801 + rep)):
            yield rep, fold, tr, te


def inner(x, y, rep, fold):
    seq = rep * 5 + fold
    sp = list(folds(x, y, 3, 4071 + seq))
    return fit_candidates(x, y, sp, 73000 + 10 * seq)


def resample(x, y, xv, yv, fits, fold):
    """Retain tuned C and gamma. Vary only the random features or landmarks."""
    for f in fits:
        if f.name in ("linear", "rbf"):
            continue
        for j in range(DRAWS):
            param = f.multiplier, f.cost, f.validation
            new = refit(x, y, f.name, param, 40900 + 100 * fold + j)
            pred = new.score.margin(xv) > 0
            yield dict(fold=fold, name=f.name, draw=j, ba=measures(yv, pred)["ba"])


def summarise(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, block in groups.items():
        def values(field):
            return np.array([a[field] for a in block])

        scores = values("ba")
        size = values("bytes")
        counts = Counter(a["name"] for a in block)
        out.append(dict(zip(keys, key), splits=len(block), ba=float(scores.mean()),
                        min_ba=float(scores.min()), max_ba=float(scores.max()),
                        accuracy=float(values("accuracy").mean()),
                        median_bytes=float(np.median(size)), max_bytes=int(size.max()),
                        flips=int(values("flips").sum()),
                        picks=" ".join(f"{k}={v}" for k, v in sorted(counts.items()))))
    return out


def run(out, verbose=True):
    candidates, decisions, draws = [], [], []
    for name in TASKS:
        x, y = load(name)
        for rep, fold, tr, te in outer(x, y):
            if verbose and not fold:
                print(name, "repeat", rep + 1, "of", REPEATS, flush=True)
            fits = inner(x[tr], y[tr], rep, fold)
            choices = list(policies(fits))
            block = {}
            for f in fits:
                margin = f.score.margin(x[te])
                reduced = f.score.cast(np.float32).margin(x[te])
                flips = int(np.count_nonzero((margin > 0) != (reduced > 0)))
                for bits, score in ((64, margin), (32, reduced)):
                    key = name, rep, fold, bits, f.name
                    row = dict(task=name, repeat=rep, fold=fold, bits=bits, name=f.name,
                               ntrain=len(tr), ntest=len(te), mult=f.multiplier, cost=f.cost,
                               inner=f.validation, bytes=f.score.nbytes * bits // 64,
                               fit_gap=f.train_gap, max_drift=float(np.max(np.abs(margin - score))),
                               flips=flips if bits == 32 else 0, **measures(y[te], score > 0))
                    candidates.append(row)
                    block[key] = row
            for bits, budget, slack, winner in choices:
                row = block[(name, rep, fold, bits, winner)]
                decisions.append(dict(task=name, repeat=rep, fold=fold, bits=bits,
                                      cap=budget, slack=slack, name=winner,
                                      **{k: row[k] for k in ("bytes", "ba", "accuracy", "flips")}))
            if name == "ionosphere" and rep == 0:
                draws.extend(resample(x[tr], y[tr], x[te], y[te], fits, fold))

    out.mkdir(parents=True, exist_ok=False)
    save(out / "folds.csv", candidates)
    # Decisions are recoverable by filtering folds using the recorded training scores.
    save(out / "models.csv", summarise(candidates, ["task", "bits", "name"]))
    save(out / "policy.csv", summarise(decisions, ["task", "bits", "cap", "slack"]))
    save(out / "redraws.csv", draws)
    if set(r["name"] for r in candidates) != set(NAMES):
        raise RuntimeError("An estimator is missing")


if __name__ == "__main__":
    import argparse
    from threadpoolctl import threadpool_limits

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    with threadpool_limits(1):
        run(ap.parse_args().out)

