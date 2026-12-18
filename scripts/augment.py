"""One sampled bitmap view per training row per epoch, under the 4 KiB cap.

Run from the repository root. The default verifies the development records
and the five augmented models in results/additional.json. Use --out with a
fresh directory to create two development tables and a separate model list.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path.cwd()))
from parity import codec, data, metrics, neural

BUDGET = 4096
SEEDS = range(221, 226)
DIRECTIONS = ("left", "right", "up", "down")
WIDTH = neural.hidden_width(64, 1, 8, BUDGET)
METHODS = ("mlp8", "augmented")


def _views(bitmap):
    x = np.asarray(bitmap)
    codec.require(
        x.ndim == 3
        and x.shape[1:] == (32, 32)
        and len(x) > 0
        and x.dtype.kind in "bui"
        and x.min() >= 0
        and x.max() <= 1,
        "Expected binary 32 by 32 images",
    )
    shifted = list(data.shifts(x))
    codec.require(tuple(label for label, _ in shifted) == DIRECTIONS, "View order changed")
    return np.stack([data.counts(x), *(raw for _, raw in shifted)])


def _check_translations(bitmap):
    """Verify direction and block sums independently using zero-padded slices."""
    views = _views(bitmap)
    padded = np.pad(bitmap, ((0, 0), (1, 1), (1, 1)))
    offsets = ((1, 1), (1, 2), (1, 0), (2, 1), (0, 1))
    for raw, (row, col) in zip(views, offsets, strict=True):
        shifted = padded[:, row : row + 32, col : col + 32]
        totals = sum(shifted[:, i::4, j::4] for i in range(4) for j in range(4))
        codec.require(np.array_equal(raw, totals.reshape(-1, 64)), "Translated counts differ")
    distinct = len({row.tobytes() for row in views.reshape(-1, 64)})
    codec.require(
        distinct == 5 * len(bitmap), "Repeated training views require an overlap audit"
    )
    print(f"Distinct training views {distinct}", flush=True)
    ink = views[0].sum(axis=1)
    for name, raw in zip(DIRECTIONS, views[1:], strict=True):
        clipped = int(np.count_nonzero(raw.sum(axis=1) < ink))
        print(f"Sources losing ink | {name} {clipped}/{len(bitmap)}", flush=True)


def _train(raw_views, digits, seed, *, augment):
    """Use the frozen optimiser with only one extra random stream for view selection."""
    y = np.asarray(digits)
    n = raw_views.shape[1]
    codec.require(
        y.shape == (n,) and y.dtype.kind in "ui" and y.min() >= 0 and y.max() <= 9,
        "Expected one integer digit per bitmap",
    )
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    seed = int(seed)
    views = raw_views / 16
    targets = (y % 2).astype(np.float64)[:, None]
    params = neural._initial(views[0], WIDTH, 1, seed)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    shuffle = np.random.default_rng(seed + 5)
    sampler = np.random.default_rng([seed, 39217])
    step = 0
    for epoch in range(neural.EPOCHS):
        lr = 0.01 * (0.03 + 0.97 * np.cos(epoch * np.pi * 0.5 / neural.EPOCHS) ** 2)
        permutation = shuffle.permutation(n)
        choices = sampler.integers(5, size=n) if augment else np.zeros(n, dtype=int)
        for start in range(0, n, neural.BATCH):
            idx = permutation[start : start + neural.BATCH]
            batch = views[choices[idx], idx]
            gradients = neural._gradients(batch, targets[idx], params)
            step += 1
            scale = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for p, g, m, u in zip(params, gradients, first, second, strict=True):
                m *= 0.9
                m += 0.1 * g
                u *= 0.999
                u += 0.001 * g * g
                p -= scale * m / (np.sqrt(u) + 1e-8)
    codec.require(step == 110 * ((n + 127) // 128), "Training schedule changed")
    blob = codec.neural(*neural._export(params, 8))
    codec.require(WIDTH == 55 and len(blob) == 4039 <= BUDGET, "Unexpected encoded network")
    if not augment:
        reference = neural._fit(views[0], targets, WIDTH, seed)
        original = codec.neural(*neural._export(reference, 8))
        codec.require(blob == original, "Single-view control differs from the frozen fit")
    return blob


def fit_augmented(bitmap_train, digit_train, seed):
    """Return just the encoded 55-unit binary model. Supply training bitmaps only."""
    with threadpool_limits(limits=1):
        return _train(_views(bitmap_train), digit_train, seed, augment=True)


def _describe(method, seed, hit, digits):
    clean = hit[0]
    all_five = hit.all(axis=0)
    broken = clean & ~all_five
    codec.require(clean.sum() - all_five.sum() == broken.sum(), "Invalid all-view accounting")
    by_digit = np.bincount(digits)
    return dict(
        dataset="optical",
        budget=BUDGET,
        method=method,
        seed=seed,
        bytes=4039,
        n=len(digits),
        clean_errors=int((~clean).sum()),
        clean_accuracy=float(clean.mean()),
        all_five_correct=int(all_five.sum()),
        all_five_accuracy=float(all_five.mean()),
        clean_broken=int(broken.sum()),
        clean_worst_digit_accuracy=float((np.bincount(digits, clean) / by_digit).min()),
        all_five_worst_digit_accuracy=float((np.bincount(digits, all_five) / by_digit).min()),
        **{
            name + "_errors": int((~mask).sum())
            for name, mask in zip(DIRECTIONS, hit[1:], strict=True)
        },
    )


def _compare(seed, before, after):
    row = dict(dataset="optical", budget=BUDGET, seed=seed, n=before.shape[1])
    for name, base, new in (
        ("clean", before[0], after[0]),
        ("all_five", before.all(axis=0), after.all(axis=0)),
    ):
        gain = int((~base & new).sum())
        loss = int((base & ~new).sum())
        codec.require(gain - loss == int(new.sum() - base.sum()), "Paired totals differ")
        row[name + "_gain"] = gain
        row[name + "_loss"] = loss
        row[name + "_change_pp"] = 100 * (gain - loss) / len(base)
    for j, name in enumerate(DIRECTIONS, 1):
        row[name + "_error_change"] = int((~after[j]).sum() - (~before[j]).sum())
    return row


def _development(ds, bitmap, seed):
    hits = {key: np.zeros((5, len(bitmap)), dtype=bool) for key in METHODS}
    for a, b in data.folds(ds):
        training = _views(bitmap[a])
        models = {
            key: _train(training, ds.digits[a], seed, augment=key == "augmented")
            for key in METHODS
        }
        held_out = _views(bitmap[b])
        for key, blob in models.items():
            model = codec.decode(blob)
            scores = model.scores(held_out.reshape(-1, 64)).reshape(5, -1)
            codec.require(np.isfinite(scores).all(), "Non-finite log odds")
            hits[key][:, b] = (scores > 0) == ds.y[b]
    rows = [_describe(key, seed, hits[key], ds.digits) for key in METHODS]
    pair = _compare(seed, hits["mlp8"], hits["augmented"])
    return rows, pair


def replay():
    ds = data.load("optical", "train")
    bitmap = data.images("train")
    _check_translations(bitmap)
    rows, pairs, models = [], [], []
    for seed in SEEDS:
        scores, pair = _development(ds, bitmap, seed)
        rows.extend(scores)
        pairs.append(pair)
        print(
            f"Seed {seed} | clean {pair['clean_change_pp']:+.3f} pp | "
            f"all five {pair['all_five_change_pp']:+.3f} pp",
            flush=True,
        )
    for seed in SEEDS:
        blob = fit_augmented(bitmap, ds.digits, seed)
        models.append(metrics.pack("optical", BUDGET, "augmented", seed, blob))
    return {"augmentation.csv": rows, "augmentation_pairs.csv": pairs}, models


def verify(folder, tables, models):
    for name, rows in tables.items():
        with (folder / name).open(encoding="utf8", newline="") as file:
            stored = list(csv.DictReader(file))
        expected = [
            {k: f"{v:.10f}" if isinstance(v, float) else str(v) for k, v in r.items()}
            for r in rows
        ]
        codec.require(stored == expected, f"Replayed rows differ for {name}")
    source = folder / "additional.json"
    if not source.exists() and folder != Path("results"):
        source = folder / "augmented_models.json"
    entries = json.loads(source.read_text(encoding="utf8"))
    selected = sorted(
        (e for e in entries if e["method"] == "augmented"), key=lambda e: e["seed"]
    )
    codec.require(selected == models, "Augmented records differ")
    for entry in selected:
        metrics.unpack(entry)


def write(folder, tables, models):
    folder.mkdir(parents=True, exist_ok=True)
    names = [*tables, "augmented_models.json"]
    codec.require(
        not any((folder / name).exists() for name in names),
        "An augmentation file exists. Choose a fresh output directory.",
    )
    for name, rows in tables.items():
        metrics.save(folder / name, rows)
    metrics.dump(folder / "augmented_models.json", models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--out", "--output", type=Path)
    dest.add_argument(
        "--verify", type=Path, nargs="?", const=Path("results"), default=Path("results")
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        tables, models = replay()
    if args.out:
        write(args.out, tables, models)
    else:
        verify(args.verify, tables, models)
    print("Checked 15 paired folds, five full training fits and the 4 KiB limit.")


if __name__ == "__main__":
    main()
