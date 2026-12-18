"""Apply the already fitted files to the official evaluation partitions."""

import csv
import json
from collections import defaultdict

import numpy as np

from .codec import decode, require
from .data import ROOT, digest, images, load, shifts
from .metrics import save, dump, metrics, unpack
from .robust import axis_flip, bounds
from .train import TASKS, SEEDS, METHODS, BUDGETS, fingerprints

RESULTS = ROOT / "results"


def rows(file):
    with file.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def locked(directory):
    record = json.loads((directory / "selection.json").read_text(encoding="utf8"))
    require(fingerprints() == record["sha256"], "Fitting code or training data changed")
    for n, h in record["artifacts"].items():
        require(digest(directory / n) == h, "Training artifact changed " + n)
    fitted = json.loads((directory / "portable.json").read_text(encoding="utf8"))
    limits = {
        (r["dataset"], int(r["budget"]), r["method"]): float(r["cutoff"])
        for r in rows(directory / "development.csv")
    }
    require(
        len(fitted["models"]) == 48
        and len(fitted["replicas"]) == 40
        and len(fitted["controls"]) == 4,
        "Incomplete model list",
    )
    items = sum((fitted[label] for label in ("models", "controls", "replicas")), [])
    ids = set()
    for r in items:
        require(
            r["id"] not in ids and r["id"] == "{dataset}-{budget}-{method}-{seed}".format(**r),
            "Unexpected model id",
        )
        ids.add(r["id"])
        unpack(r)
    return items, record["choices"], limits


def agreement(y, first, second):
    one = first == y
    two = second == y
    return dict(
        both_right=int((one & two).sum()),
        first_only=int((one & ~two).sum()),
        second_only=int((~one & two).sum()),
        both_wrong=int((~one & ~two).sum()),
    )


def cluster_contrast(y, groups, first, second):
    """Paired group bootstrap. Never pull single rows independently."""
    q = np.unique(groups)
    parts = np.empty((len(q), 4), int)
    delta = (first == y).astype(int) - (second == y).astype(int)
    for j, g in enumerate(q):
        even = (groups == g) & (y == 0)
        odd = (groups == g) & (y == 1)
        parts[j] = [even.sum(), odd.sum(), delta[even].sum(), delta[odd].sum()]
    require(parts[:, :2].min() > 0, "Single-parity group")

    def difference(a):
        return 0.5 * (a[..., 2] / a[..., 0] + a[..., 3] / a[..., 1])

    index = np.random.default_rng(41207).integers(0, len(q), size=(10000, len(q)))
    boot = difference(parts[index].sum(axis=1))
    leave = difference(parts.sum(axis=0) - parts)
    per = difference(parts)
    return {
        k: float(v)
        for k, v in dict(
            difference=difference(parts.sum(axis=0)),
            bootstrap_low=np.quantile(boot, 0.025),
            bootstrap_high=np.quantile(boot, 0.975),
            omit_low=leave.min(),
            omit_high=leave.max(),
            mean_group=per.mean(),
        ).items()
    } | dict(
        group_count=len(q),
        wins=int((per > 0).sum()),
        ties=int((per == 0).sum()),
        losses=int((per < 0).sum()),
    )


def review(d, y, margin, cutoff):
    kept = np.abs(margin) > cutoff
    wrong = (margin > 0) != y
    n = int(kept.sum())
    return dict(
        cutoff=cutoff,
        threshold_bytes=d + 8,
        retained=n,
        reviewed=len(y) - n,
        retained_errors=int((kept & wrong).sum()),
        caught=int((~kept & wrong).sum()),
        coverage=n / len(y),
        error_if_retained=float(wrong[kept].mean()) if n else None,
    )


def subgroup(data, pred):
    y = data.y
    for number in range(10):
        mask = data.digits == number
        yield dict(
            unit="digit",
            level=number,
            n=int(mask.sum()),
            errors=int((pred[mask] != y[mask]).sum()),
        )
    if data.name == "pen":
        for g in np.unique(data.groups):
            mask = data.groups == g
            yield dict(
                unit="group",
                level=int(g),
                n=int(mask.sum()),
                errors=int((pred[mask] != y[mask]).sum()),
            )
        for one in [True, False]:
            mask = (data.strokes == 1) == one
            yield dict(
                unit="strokes",
                level="one" if one else "more",
                n=int(mask.sum()),
                errors=int((pred[mask] != y[mask]).sum()),
            )


def stability(data, blob, margin, translations):
    model = decode(blob)
    pred = margin > 0
    correct = pred == data.y
    lo, hi = bounds(model, data.raw, 1)
    stable = (lo > 1e-8) | (hi < -1e-8)
    axis = axis_flip(model, data.raw, limit=4)
    require(not np.any(stable & (axis <= 1)), "Axis witness contradicts box bound")
    out = dict(
        n=len(pred),
        correct=int(correct.sum()),
        box_stable=int(stable.sum()),
        stable_correct=int((stable & correct).sum()),
        axis_one=int((axis == 1).sum()),
        axis_four=int((axis <= 4).sum()),
        lost_one=int(((axis == 1) & correct).sum()),
        lost_four=int(((axis <= 4) & correct).sum()),
    )
    if translations:
        versions = np.stack([model.scores(x) > 0 for x in translations.values()])
        wrong = versions != data.y
        details = [
            dict(
                shift=key,
                errors=int(z.sum()),
                flips=int((v != pred).sum()),
                was_right=int((z & correct).sum()),
                was_wrong=int((~z & ~correct).sum()),
            )
            for key, z, v in zip(translations, wrong, versions)
        ]
        out.update(
            failed_shift=int((correct & np.any(wrong, axis=0)).sum()),
            correct_all_five=int((correct & ~np.any(wrong, axis=0)).sum()),
        )
        return out, details
    return dict(**out, failed_shift=None, correct_all_five=None), []


def evaluate(directory, output, stress=True):
    items, choices, limits = locked(directory)
    output.mkdir(exist_ok=False, parents=True)
    tables = defaultdict(list)
    contrast = {}
    for name in TASKS:
        print("Evaluate", name, flush=True)
        data = load(name, "test")
        train = load(name, "train")
        originals = set(map(bytes, train.raw))
        overlap = sum(bytes(x) in originals for x in data.raw)
        unique = len(set(map(bytes, data.raw)))
        print(
            "Identical input rows in train",
            overlap,
            "Distinct test patterns",
            unique,
            flush=True,
        )
        translations = dict(shifts(images("test"))) if name == "optical" and stress else {}
        predictions = {}
        for rec in items:
            if rec["dataset"] != name:
                continue
            b, m, seed = rec["budget"], rec["method"], rec["seed"]
            blob = unpack(rec)
            margin = decode(blob).scores(data.raw)
            pred = margin > 0
            key = dict(dataset=name, budget=b, method=m, seed=seed)
            detail = dict(
                **key, bytes=len(blob), width=rec["width"], **metrics(data.digits, margin)
            )
            if seed != SEEDS[0]:
                tables["replicas"].append(detail)
                continue
            predictions[b, m] = pred
            tables["scores"].append(dict(**detail, overlap=overlap, distinct=unique))
            if b == 0:
                continue
            for r in subgroup(data, pred):
                tables["subgroups"].append(dict(**key, **r))
            tables["review"].append(
                dict(**key, **review(len(blob), data.y, margin, limits[name, b, m]))
            )
            if b == 4096:
                tables["replicas"].append(detail)
                if stress:
                    s, t = stability(data, blob, margin, translations)
                    tables["stability"].append(dict(**key, **s))
                    tables["translations"].extend(dict(**key, **v) for v in t)
        for b in BUDGETS:
            pairs = [
                ("refined", "mlp8"),
                ("refined", "greedy"),
                ("greedy", "uniform"),
                ("mlp8same", "mlp32"),
                ("mlp8", "mlp8same"),
                ("digit8", "mlp8"),
            ]
            for first, second in pairs:
                a, c = predictions[b, first], predictions[b, second]
                tables["pairs"].append(
                    dict(
                        dataset=name,
                        budget=b,
                        first=first,
                        second=second,
                        **agreement(data.y, a, c)
                    )
                )
        a, c = predictions[4096, "refined"], predictions[4096, "mlp8"]
        if name == "pen":
            contrast = cluster_contrast(data.y, data.groups, a, c)
        for m in METHODS:
            flips = predictions[4096, m] != predictions[0, "teacher32"]
            tables["matching"].append(
                dict(dataset=name, method=m, mismatches=int(flips.sum()), n=len(data.y))
            )
        for b in BUDGETS:
            for m in METHODS:
                require((b, m) in predictions, "Incomplete comparison")
        for k in ("teacher32", "teacher8"):
            require((0, k) in predictions, "Missing full SVM")
    dump(output / "writer_contrast.json", contrast)
    for key, records in tables.items():
        save(output / (key + ".csv"), records)
    print("Saved", sum(map(len, tables.values())), "checks and comparisons.", flush=True)
