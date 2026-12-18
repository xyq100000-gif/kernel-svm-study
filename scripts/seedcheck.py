"""Replay ten paired comparisons on the same 14 anonymous pen groups.

Run from the repository root. The default verifies results/seedcheck.csv.
Use --out PATH for a new CSV. The script reads fitted files and never trains
or reselects models.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from parity.codec import require, score
from parity.data import digest
from parity.metrics import save, unpack

RESULTS = ROOT / "results"
COMPARATORS = ("mlp8", "mlp8same")
SEEDS = range(221, 226)


def records(name):
    return json.loads((RESULTS / name).read_text(encoding="utf8"))


def inputs():
    # Only the feature matrix, parity labels and local group membership are used.
    matrix = np.loadtxt(ROOT / "data" / "pen.test.csv", dtype=np.int64, delimiter=",")
    anonymous = np.loadtxt(ROOT / "data" / "pen.test.groups", dtype=np.int64)
    groups, index = np.unique(anonymous, return_inverse=True)
    require(
        matrix.shape == (3498, 17) and index.shape == (3498,) and len(groups) == 14,
        "Unexpected evaluation partition",
    )
    raw = matrix[:, :16]
    y = matrix[:, 16] % 2
    require(np.all((0 <= matrix[:, 16]) & (matrix[:, 16] <= 9)), "Invalid digit")
    selection = records("selection.json")
    require(
        selection["choices"]["pen"]["at_budget"]["4096"] == "mlp8same",
        "Revisit the development choice",
    )
    require(
        selection["artifacts"]["portable.json"] == digest(RESULTS / "portable.json"),
        "Fitted files changed",
    )
    files = records("portable.json")
    predictions = {}
    for item in files["models"] + files["replicas"]:
        if item["dataset"] != "pen" or item["budget"] != 4096:
            continue
        key = item["method"], item["seed"]
        if key[0] not in COMPARATORS and key != ("refined", 221):
            continue
        require(key not in predictions, "Duplicate fitted model")
        margins = score(unpack(item), raw)
        require(np.isfinite(margins).all(), "Non-finite score")
        predictions[key] = margins > 0
    return y, index, predictions


def contrast(y, group, one, two, draws, signs):
    """Reweight both parity counts in each writer bootstrap draw."""
    k = draws.shape[1]
    a = one == y
    b = two == y
    net = a.astype(np.int64) - b.astype(np.int64)
    counts = np.zeros((k, 2), dtype=np.int64)
    gain = np.zeros_like(counts)
    np.add.at(counts, (group, y), 1)
    np.add.at(gain, (group, y), net)
    require(counts.min() > 0, "A group lacks a parity class")
    total = counts.sum(axis=0)

    def ba(hit):
        return float(np.mean(np.bincount(y[hit], minlength=2) / total))

    first_ba, second_ba = ba(a), ba(b)
    delta = first_ba - second_ba
    boot = np.mean(gain[draws].sum(axis=1) / counts[draws].sum(axis=1), axis=1)
    low, high = np.quantile(boot, [0.025, 0.975], method="linear")
    # Use exact integer numerators for within-group signs and pooled sign flips.
    local = (gain * counts[:, ::-1]).sum(axis=1)
    weighted = gain @ total[::-1]
    require(
        abs(delta - weighted.sum() / (2 * total[0] * total[1])) < 1e-14, "Pooled difference"
    )
    extreme = int(np.count_nonzero(np.abs(signs @ weighted) >= abs(weighted.sum())))
    largest = np.sort(gain.sum(axis=1))[-2:][::-1]
    omissions = np.asarray(list(itertools.combinations(range(k), 2)))
    leave = np.mean(
        (gain.sum(axis=0) - gain[omissions].sum(axis=1))
        / (total - counts[omissions].sum(axis=1)),
        axis=1,
    )
    return dict(
        n=len(y),
        group_count=k,
        first_errors=int((~a).sum()),
        second_errors=int((~b).sum()),
        first_ba=first_ba,
        second_ba=second_ba,
        difference=delta,
        bootstrap_low=float(low),
        bootstrap_high=float(high),
        wins=int((local > 0).sum()),
        ties=int((local == 0).sum()),
        losses=int((local < 0).sum()),
        first_only=int((a & ~b).sum()),
        second_only=int((~a & b).sum()),
        net_correct=int(net.sum()),
        largest_group_net=int(largest[0]),
        second_group_net=int(largest[1]),
        top_two_net=int(largest.sum()),
        omit_two_low=float(leave.min()),
        omit_two_high=float(leave.max()),
        signflip_extreme=extreme,
        signflip_total=len(signs),
        signflip_p_two_sided=extreme / len(signs),
    )


def replay():
    y, group, predictions = inputs()
    first = predictions["refined", 221]
    k = len(np.unique(group))
    draws = np.random.default_rng(41207).integers(k, size=(10000, k))
    signs = np.asarray(list(itertools.product((-1, 1), repeat=k)), dtype=np.int64)
    rows = []
    for method in COMPARATORS:
        for seed in SEEDS:
            role = "primary" if method == "mlp8" else "development_choice"
            if seed != 221:
                role = "seed_sensitivity" if method == "mlp8" else "choice_seed_sensitivity"
            record = contrast(y, group, first, predictions[method, seed], draws, signs)
            rows.append(
                dict(
                    dataset="pen",
                    budget=4096,
                    first="refined",
                    first_seed=221,
                    second=method,
                    seed=seed,
                    role=role,
                    **record,
                )
            )
    primary = records("writer_contrast.json")
    for key in ("difference", "bootstrap_low", "bootstrap_high", "wins", "ties", "losses"):
        require(abs(rows[0][key] - primary[key]) < 1e-13, "Primary comparison differs")
    with (RESULTS / "replicas.csv").open(encoding="utf8", newline="") as f:
        previous = {
            (r["method"], int(r["seed"])): r
            for r in csv.DictReader(f)
            if r["dataset"] == "pen" and int(r["budget"]) == 4096
        }
    for row in rows:
        for side, seed in (("first", 221), ("second", row["seed"])):
            ref = previous[row[side], seed]
            require(
                row[side + "_errors"] == int(ref["errors"])
                and abs(row[side + "_ba"] - float(ref["ba"])) < 5.1e-11,
                "Replica mismatch",
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="Create a new CSV or write to a directory")
    mode.add_argument("--verify", type=Path, default=RESULTS / "seedcheck.csv")
    args = parser.parse_args()
    path = args.out or args.verify
    if path.suffix.lower() != ".csv":
        path = path / "seedcheck.csv"
    with threadpool_limits(limits=1):
        rows = replay()
    if args.out:
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, rows)
    else:
        with path.open(encoding="utf8", newline="") as f:
            actual = list(csv.DictReader(f))
        expected = [
            {k: f"{v:.10f}" if isinstance(v, float) else str(v) for k, v in row.items()}
            for row in rows
        ]
        require(actual == expected, "Seed sensitivity table differs")
    for row in rows:
        print(
            f"{row['second']} | {row['seed']} | BA change {100*row['difference']:+.3f} pp | "
            f"95% interval [{100*row['bootstrap_low']:+.3f}, {100*row['bootstrap_high']:+.3f}] pp | "
            f"two-sided sign flip {row['signflip_p_two_sided']:.6f}"
        )


if __name__ == "__main__":
    main()
