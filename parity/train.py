"""Train, cross-fit and select without accessing either test file."""

from collections import defaultdict
import numpy as np
from sklearn.svm import SVC

from . import codec, kernels, neural
from .codec import require
from .data import ROOT, load, folds, digest
from .metrics import metrics, pack, dump, save

SEED = 221
SEEDS = tuple(range(221, 226))
BUDGETS = (1024, 2048, 4096)
METHODS = ("linear", "uniform", "greedy", "refined", "mlp32", "mlp8same", "mlp8", "digit8")
TASKS = ("optical", "pen")


def fingerprints():
    files = ["docs/design.md"] + [
        "parity/" + n + ".py"
        for n in ("data", "codec", "metrics", "train", "kernels", "neural")
    ]
    files += [
        f"data/{n}"
        for n in (
            "optical.train.csv",
            "optical.train.hex",
            "pen.train.csv",
            "pen.train.groups",
            "pen.train.strokes",
        )
    ]
    return {f: digest(ROOT / f) for f in files}


def scores(row, raw):
    return codec.score(row, raw)


def threshold(oof):
    return float(np.quantile(np.abs(oof), 0.1, method="lower"))


def decide(entries):
    ranked = lambda r: (-r["ba"], r["bytes"], r["method"])
    best = max(r["ba"] for r in entries)
    finalists = [r for r in entries if r["ba"] >= best - 0.005]
    small = min(finalists, key=lambda r: (r["bytes"], -r["ba"], r["budget"], r["method"]))
    keep = {
        str(b): min([r for r in entries if r["budget"] == b], key=ranked)["method"]
        for b in BUDGETS
    }
    return dict(
        at_budget=keep,
        smallest_near_best={k: small[k] for k in ("method", "budget", "bytes", "ba")},
    )


def fit_common(data):
    x = data.x
    linear = SVC(C=1.0, kernel="linear", tol=1e-4).fit(x, data.y)
    teacher = kernels.fit_teacher(x, data.digits, groups=data.groups)
    refs = {
        "teacher32": codec.radial(
            teacher.support_vectors_,
            teacher.dual_coef_[0],
            teacher.intercept_[0],
            teacher._gamma,
            32,
        ),
        "teacher8": codec.radial(*kernels.direct_teacher(teacher)),
    }
    return teacher, codec.linear(linear.coef_[0], linear.intercept_[0]), refs


def variants(data, common, budget, seed):
    teacher, l, _ = common
    nets = neural.fit_variants(data.x, data.digits, budget, seed)
    rad = kernels.fit_variants(data.x, data.digits, teacher, budget, seed)
    files = {"linear": l}
    files.update({k: codec.radial(*v) for k, v in rad.items()})
    files.update({k: codec.neural(*v) for k, v in nets.items()})
    require(
        set(files) == set(METHODS) and all(0 < len(f) <= budget for f in files.values()),
        "Missing or oversize method",
    )
    return files


def crossfit(data, tables):
    oof = defaultdict(lambda: np.full(len(data.y), np.nan))
    target = np.zeros(len(data.y))
    for f, (a, b) in enumerate(folds(data)):
        print(f"Fit {data.name} development fold {f}", flush=True)
        train, val = data.subset(a), data.subset(b)
        common = fit_common(train)
        targets = common[0].decision_function(val.x)
        target[b] = targets
        teacher_scores(common[0], data.name, str(f), tables)
        for k, raw in common[2].items():
            oof[0, k][b] = scores(raw, val.raw)
        for budget in BUDGETS:
            for method, blob in variants(train, common, budget, SEED).items():
                y = scores(blob, val.raw)
                oof[budget, method][b] = y
                tables["folds"].append(
                    dict(
                        dataset=data.name,
                        fold=f,
                        budget=budget,
                        method=method,
                        bytes=len(blob),
                        **metrics(val.digits, y),
                    )
                )
    rows = {}
    for (budget, m), v in oof.items():
        require(np.isfinite(v).all(), "Missing OOF decision")
        support = m in ("greedy", "uniform", "refined", "teacher32", "teacher8")
        rows[budget, m] = dict(
            dataset=data.name,
            budget=budget,
            method=m,
            **metrics(data.digits, v),
            cutoff=threshold(v),
            teacher_flips=int(((target > 0) != (v > 0)).sum()) if support else None,
            teacher_rmse=float(np.mean((target - v) ** 2) ** 0.5) if support else None,
        )
    return rows


def teacher_scores(s, name, fold, tables):
    for (c, mult), n in s.selection_counts_.items():
        tables["teachers"].append(
            dict(
                dataset=name,
                fold=fold,
                C=c,
                multiplier=mult,
                correct=n,
                selected=int(c == s.C and mult == s.scale_multiplier_),
                fitted_gamma=float(s._gamma),
                support=len(s.support_vectors_),
            )
        )


def develop(output):
    output.mkdir(parents=True, exist_ok=False)
    stamp = fingerprints()
    tables = defaultdict(list)
    state = dict(models=[], controls=[], replicas=[])
    choices = {}
    for name in TASKS:
        data = load(name, "train")
        dev = crossfit(data, tables)
        print(f"Full training partition | {name}", flush=True)
        common = fit_common(data)
        teacher_scores(common[0], name, "full", tables)
        for m, f in common[2].items():
            state["controls"].append(pack(name, 0, m, SEED, f))
            dev[0, m]["bytes"] = len(f)
        for budget in BUDGETS:
            main = variants(data, common, budget, SEED)
            for m, f in main.items():
                state["models"].append(pack(name, budget, m, SEED, f))
                dev[budget, m]["bytes"] = len(f)
        for seed in SEEDS[1:]:
            replica = variants(data, common, budget=4096, seed=seed)
            for m, f in replica.items():
                if m in ("linear", "greedy", "refined"):
                    require(f == main[m], "Unexpected random variation")
                else:
                    state["replicas"].append(pack(name, 4096, m, seed, f))
        choices[name] = decide([r for r in dev.values() if r["budget"]])
        tables["development"].extend(dev.values())
    require(fingerprints() == stamp, "Input or implementation changed during fitting")
    for k, v in tables.items():
        save(output / (k + ".csv"), v)
    dump(output / "portable.json", state)
    record = dict(
        choices=choices,
        sha256=stamp,
        artifacts={
            n: digest(output / n)
            for n in ("development.csv", "folds.csv", "teachers.csv", "portable.json")
        },
    )
    dump(output / "selection.json", record)
    print("Training-only selection", choices, flush=True)
