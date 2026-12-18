"""Replay the fixed hard-label diagnostic on training data only.

The --out option writes one paired development table and two 4 KiB model
files into a new directory. Without it the script checks the table and
prints the hashes of the two rebuilt models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from io import StringIO
from numbers import Integral
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "kernel_screen.py").exists() else HERE.parent))
import kernel_screen as pilot

import numpy as np
from sklearn.model_selection import StratifiedKFold

from parity import codec
from parity.kernels import _ols_order, _quantize, _rbf, fit_teacher, fit_variants

BUDGETS = (1024, 2048, 4096)


def fit_hard(x, digits, teacher, budget, seed=221):
    """Return the deterministic pilot100 greedy/joint student with hard share one.

    The seed identifies the study run. Greedy selection and the constrained
    solver use no random draws.
    """
    x = np.ascontiguousarray(x, dtype=float)
    labels = np.asarray(digits).astype(np.int64, copy=False) % 2
    if x.ndim != 2 or labels.shape != (len(x),):
        raise ValueError("Expected one training digit per row")
    if isinstance(budget, bool) or not isinstance(budget, Integral):
        raise ValueError("Budget must be an integer number of bytes")
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected scaled inputs")
    sv = teacher.support_vectors_
    h = min(len(sv), (int(budget) - 20) // (x.shape[1] + 4))
    if h < 1:
        raise ValueError("Cannot accommodate one centre")
    gamma = teacher._gamma
    original = _rbf(x, sv, gamma) @ teacher.dual_coef_[0] + teacher.intercept_[0]
    z = _quantize(sv)
    if h < len(sv):
        order = _ols_order(_rbf(x, z, gamma), original, h)
        if len(order) != h:
            raise ValueError("Greedy support columns did not reach the study rank")
        z = z[order]
    target = np.mean(abs(original)) * (2 * labels - 1)
    return pilot.trial(z, x, target, teacher, "joint", 100)


def load_training(dataset):
    path = pilot.ROOT / "data"
    raw = np.loadtxt(path / f"{dataset}.train.csv", delimiter=",", dtype=np.int64)
    digits = raw[:, -1]
    x = np.ascontiguousarray(raw[:, :-1] / {"optical": 16, "pen": 100}[dataset])
    groups = None
    if dataset == "pen":
        groups = np.loadtxt(path / "pen.train.groups", dtype=int)
        fold = groups % 3
    else:
        split = StratifiedKFold(n_splits=3, shuffle=True, random_state=3071)
        fold = np.empty(len(x), dtype=int)
        for j, (_, va) in enumerate(split.split(x, digits)):
            fold[va] = j
    return x, raw[:, :-1], digits, groups, fold


def summarise(dataset, budget, fold, blocks):
    values = np.concatenate(blocks)
    y, teacher, refined, hard = values.T
    y = y.astype(int)
    wrong = [(score > 0) != y for score in (teacher, refined, hard)]

    def balanced_accuracy(miss):
        return 1 - 0.5 * (miss[y == 0].mean() + miss[y == 1].mean())

    ba = list(map(balanced_accuracy, wrong))
    return dict(
        dataset=dataset,
        budget=budget,
        fold=fold,
        n=len(y),
        teacher_errors=int(wrong[0].sum()),
        refined_errors=int(wrong[1].sum()),
        hard_errors=int(wrong[2].sum()),
        teacher_ba=ba[0],
        refined_ba=ba[1],
        hard_ba=ba[2],
        hard_minus_refined_ba=ba[2] - ba[1],
        only_hard_correct=int((~wrong[2] & wrong[1]).sum()),
        only_refined_correct=int((wrong[2] & ~wrong[1]).sum()),
        refined_disagreements=int((wrong[0] ^ wrong[1]).sum()),
        hard_disagreements=int((wrong[0] ^ wrong[2]).sum()),
        refined_rmse=np.sqrt(np.mean((refined - teacher) ** 2)),
        hard_rmse=np.sqrt(np.mean((hard - teacher) ** 2)),
    )


def study(dataset):
    x, raw, digits, groups, fold = load_training(dataset)
    scores = {budget: [] for budget in BUDGETS}
    for j in range(3):
        train, val = fold != j, fold == j
        local = groups[train] if groups is not None else None
        xt, dt = x[train], digits[train]
        t = fit_teacher(xt, dt, groups=local)
        reference = t.decision_function(x[val])
        for budget in BUDGETS:
            hard = codec.radial(*fit_hard(xt, dt, t, budget))
            refined = codec.radial(*fit_variants(xt, dt, t, budget)["refined"])
            if len(hard) != len(refined) or len(hard) > budget:
                raise ValueError("Student budgets differ")
            scores[budget].append(
                np.column_stack(
                    (
                        digits[val] % 2,
                        reference,
                        codec.score(refined, raw[val]),
                        codec.score(hard, raw[val]),
                    )
                )
            )
    summary = []
    for budget, blocks in scores.items():
        for j, block in enumerate(blocks):
            summary.append(summarise(dataset, budget, str(j), [block]))
        summary.append(summarise(dataset, budget, "1+2", blocks[1:]))
        summary.append(summarise(dataset, budget, "all", blocks))
    final_teacher = fit_teacher(x, digits, groups=groups)
    model = codec.radial(*fit_hard(x, digits, final_teacher, 4096))
    if len(model) > 4096 or not np.isfinite(codec.score(model, raw)).all():
        raise ValueError("Invalid model file")
    return summary, model


def replay():
    records, files = [], {}
    for dataset in ("optical", "pen"):
        summary, model = study(dataset)
        records.extend(summary)
        name = f"{dataset}-4096-hard-221.bin"
        files[name] = model
        print(name, len(model), hashlib.sha256(model).hexdigest(), flush=True)
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow(
            {
                k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                for k, v in row.items()
            }
        )
    files["kernel_followup.csv"] = text.getvalue().encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for the table and model files")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new directory")
    files = replay()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, body in files.items():
            with (args.out / name).open("xb") as f:
                f.write(body)
    else:
        name = "kernel_followup.csv"
        if files[name] != (pilot.ROOT / "results" / name).read_bytes():
            raise ValueError("Results differ from the paired development table")
        import json
        from parity.metrics import unpack

        extras = json.loads((pilot.ROOT / "results/additional.json").read_text(encoding="utf8"))
        for dataset in ("pen", "optical"):
            (match,) = [r for r in extras if r["method"] == "hard" and r["dataset"] == dataset]
            if unpack(match) != files[f"{dataset}-4096-hard-221.bin"]:
                raise ValueError("Mismatch in hard-label challenger parameters")
        print("Verified all 30 paired records and both trained challengers.")


if __name__ == "__main__":
    main()
