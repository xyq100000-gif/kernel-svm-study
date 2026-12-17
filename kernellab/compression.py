"""Evaluate a fixed reduction rule using the original outer folds."""
from pathlib import Path

import numpy as np

from .codec import FORMATS, pack, unpack
from .data import TASKS, load
from .models import measures, refit
from .reduction import reduced_scores
from .study import outer, records, save

BUDGETS = (1, 2, 4, 8, 16)
RANDOM_DRAWS = 5


def run(out, trial):
    rows = []
    fitted = {(r["task"], int(r["repeat"]), int(r["fold"])): r
              for r in records(trial / "folds.csv") if r["name"] == "rbf" and r["bits"] == "64"}
    for task in TASKS:
        x, y = load(task)
        for rep, fold, tr, te in outer(x, y):
            old = fitted[task, rep, fold]
            # Only training-selected hyperparameters are read. Outer scores play no role.
            p = float(old["mult"]), float(old["cost"]), float(old["inner"])
            teacher = refit(x[tr], y[tr], "rbf", p, 0).score
            base = teacher.margin(x[te])
            for j in range(RANDOM_DRAWS + 1):
                method = "greedy" if not j else "random"
                for budget, fmt, full in reduced_scores(x[tr], teacher, BUDGETS, method,
                                                     65500 + (rep * 5 + fold) * 10 + j, FORMATS):
                    buf = pack(full, fmt)
                    if len(buf) > budget * 1024:
                        raise ArithmeticError("Oversize file")
                    model = unpack(buf)
                    margin = model.margin(x[te])
                    original = full.margin(x[te])
                    rows.append(dict(task=task, repeat=rep, fold=fold, method=method,
                                     fmt=fmt, draw=j, cap=budget, centres=len(model.basis),
                                     teacher_centres=len(teacher.basis), bytes=len(buf),
                                     teacher_bytes=teacher.nbytes + 8, n=len(te),
                                     changed=int(np.sum((margin > 0) != (original > 0))),
                                     disagree=int(np.count_nonzero((margin > 0) != (base > 0))),
                                     test_rmse=float(np.mean((margin - base)**2)**.5),
                                     **measures(y[te], margin > 0)))
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("task", "repeat", "fold", "fmt", "cap", "method"))
        groups.setdefault(key, []).append(row)
    summary = []
    for key, block in sorted(groups.items()):
        task, rep, fold, fmt, cap, how = key
        first = block[0]
        if len(block) != (1 if how == "greedy" else RANDOM_DRAWS):
            raise ArithmeticError("Missing draws")
        summary.append(dict(task=task, repeat=rep, fold=fold, fmt=fmt, cap=cap, method=how,
                            n=first["n"], draws=len(block), teacher_bytes=first["teacher_bytes"],
                            **{k: float(np.mean([r[k] for r in block])) for k in
                               ("centres", "bytes", "changed", "disagree", "test_rmse", "ba", "accuracy")},
                            min_ba=min(r["ba"] for r in block), max_ba=max(r["ba"] for r in block)))
    save(out / "compression.csv", summary)


if __name__ == "__main__":
    import argparse
    from threadpoolctl import threadpool_limits

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trial", type=Path)
    d = ap.parse_args().trial
    with threadpool_limits(1):
        run(d, d)

