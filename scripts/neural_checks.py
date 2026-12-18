"""Development-only neural diagnostics using the shared parameter codec.

Run from the repository root. The default prints results and writes nothing.
Use --screen-only for the compact regularisation screen on fold zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from parity import codec, neural

SOURCES = {
    "optical": (
        "optical.train.csv",
        16,
        "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    ),
    "pen": (
        "pen.train.csv",
        100,
        "13a29b9cc1b40503c51030840092d32e0e99efcbd5331146f832a2e815bb4c35",
    ),
}
GROUP_HASH = "edfa56747dac8f5410785a3c5708c9caf070462994e106e6451984366fbee583"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, expected):
    data = (ROOT / "data" / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == expected, "Training input changed")
    return np.loadtxt(io.BytesIO(data), dtype=np.int64, delimiter=",")


def dataset(name):
    filename, maximum, digest = SOURCES[name]
    a = read(filename, digest)
    raw, y = a[:, :-1], a[:, -1]
    if name == "pen":
        writer = read("pen.train.groups", GROUP_HASH)
        folds = [
            (np.flatnonzero(writer % 3 != k), np.flatnonzero(writer % 3 == k))
            for k in range(3)
        ]
        require([len(b) for _, b in folds] == [2498, 2497, 2499], "Writer fold sizes changed")
        for train, valid in folds:
            require(len(set(writer[valid])) == 10, "Expected ten validation writers")
            require(set(writer[train]).isdisjoint(writer[valid]), "Writer overlap")
    else:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=3071)
        folds = list(cv.split(raw, y))
    seen = np.concatenate([b for _, b in folds])
    require(np.array_equal(np.sort(seen), np.arange(len(y))), "Incomplete partition")
    return raw, raw / maximum, y, folds


def metrics(scores, digits):
    odd = digits % 2
    hit = (scores > 0) == odd
    p = expit(scores)
    per = np.bincount(digits, hit) / np.bincount(digits)
    bins = np.minimum(np.floor(10 * p), 9).astype(int)
    return dict(
        hits=int(hit.sum()),
        accuracy=hit.mean(),
        worst_digit=int(per.argmin()),
        worst_accuracy=per.min(),
        nll=np.mean(np.logaddexp(0, (1 - 2 * odd) * scores)),
        brier=np.mean((p - odd) ** 2),
        ece10=np.abs(np.bincount(bins, p - odd)).sum() / len(digits),
    )


def evaluate(name, data, budget, seed, screen=False):
    raw, x, digits, folds = data
    if screen:
        folds = folds[:1]
    rows = np.concatenate([b for _, b in folds])
    outputs = {}
    sizes = {}
    for train, valid in folds:
        models = neural.fit_variants(x[train], digits[train], budget, seed=seed)
        for original, same in zip(models["mlp32"][:-1], models["mlp8same"][:-1], strict=True):
            require(np.array_equal(original, same), "Matched-width weights differ")
        for model, params in models.items():
            blob = codec.neural(*params)
            predictor = codec.decode(blob)
            hidden = predictor.hidden
            require(len(blob) <= budget, "Encoded model exceeds the cap")
            if model in sizes:
                require(sizes[model] == (hidden, len(blob)), "Storage changed across folds")
            sizes[model] = hidden, len(blob)
            block = outputs.setdefault(model, np.full(len(raw), np.nan))
            block[valid] = predictor.scores(raw[valid])
    for model, block in outputs.items():
        values = block[rows]
        require(np.isfinite(values).all(), "Missing predictions")
        h, size = sizes[model]
        changes = (values > 0) != (outputs["mlp32"][rows] > 0)
        yield dict(
            data=name,
            seed=seed,
            budget=budget,
            model=model,
            width=h,
            bytes=size,
            rows=len(rows),
            **metrics(values, digits[rows]),
            changed_vs_mlp32=int(changes.sum()),
        )


def screen(panels):
    # The override is local to this process. The production fit stays unchanged.
    for name, data in panels.items():
        for budget in (1024, 4096):
            for reg in (0.00002, 0.00006, 0.0002):
                with patch.object(neural, "L2", reg):
                    rows = list(evaluate(name, data, budget, 221, screen=True))
                for row in rows:
                    yield dict(l2=reg, **row)


def all_folds(panels):
    for seed in range(221, 226):
        for name, data in panels.items():
            for budget in (1024, 2048, 4096):
                yield from evaluate(name, data, budget, seed)
        print(f"Replayed three folds at seed {seed}", flush=True)


def report(rows):
    pairs = {}
    for r in rows:
        key = r["data"], r["seed"], r["budget"]
        pairs.setdefault(key, {})[r["model"]] = r
    require(len(pairs) == 30 and len(rows) == 120, "Missing model comparisons")
    matched = []
    for group in pairs.values():
        matched.append(abs(group["mlp32"]["accuracy"] - group["mlp8same"]["accuracy"]))
    print(f"Largest fixed-width change {100*max(matched):.4f} percentage points")
    for key, direction in (
        ("hits", 1),
        ("worst_accuracy", 1),
        ("nll", -1),
        ("brier", -1),
        ("ece10", -1),
    ):
        signs = [
            np.sign(direction * (g["mlp8"][key] - g["mlp8same"][key])) for g in pairs.values()
        ]
        print(
            f"Wider int8 fit | {key} | better {signs.count(1)} equal {signs.count(0)} worse {signs.count(-1)}"
        )


def check_table(rows, name, args):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()}
        )
    payload = buffer.getvalue().encode("utf8")
    if args.verify:
        existing = (args.verify / name).read_bytes().replace(b"\r\n", b"\n")
        require(existing == payload, f"Replay differs for {name}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        target = args.output / name
        if target.exists():
            require(
                target.read_bytes().replace(b"\r\n", b"\n") == payload,
                f"Existing {name} differs. Choose a fresh output directory.",
            )
        else:
            with target.open("xb") as file:
                file.write(payload)
    print(
        f"{name} | {len(rows)} rows | sha256 {hashlib.sha256(payload).hexdigest()}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen-only", action="store_true")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument(
        "--output", type=Path, help="Write missing tables without overwriting files"
    )
    dest.add_argument("--verify", type=Path, help="Compare both tables without writing")
    args = p.parse_args()
    panels = {name: dataset(name) for name in SOURCES}
    with threadpool_limits(limits=1):
        early = list(screen(panels))
        require(len(early) == 48 and neural.L2 == 0.0002, "Unexpected regularisation screen")
        check_table(early, "neural_screen.csv", args)
        for reg in (0.00002, 0.00006, 0.0002):
            batch = [r for r in early if r["l2"] == reg and r["model"] != "mlp8same"]
            print(
                f"L2 {reg:g} | mean fold-zero log loss {np.mean([r['nll'] for r in batch]):.5f}"
            )
        if not args.screen_only:
            complete = list(all_folds(panels))
            check_table(complete, "neural_folds.csv", args)
            report(complete)


if __name__ == "__main__":
    main()
