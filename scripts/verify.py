"""Check stored comparisons and every primary classification without retraining."""

import base64
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parity.codec import require, score
from parity.data import ROOT, load, digest, images
from parity.evaluate import RESULTS, locked, rows
from parity.metrics import unpack
from parity.train import TASKS


def table(key):
    return rows(RESULTS / (key + ".csv"))


def verify_files():
    record = json.loads((RESULTS / "pretest.json").read_text(encoding="utf8"))
    for path, h in record.items():
        require(digest(ROOT / path) == h, "Check pre-evaluation snapshot " + path)
    with (ROOT / "data/checksums.json").open(encoding="utf8") as f:
        for name, expected in json.load(f).items():
            require(digest(ROOT / "data" / name) == expected, name)
    images("train")
    images("test")


def check_predictions(items):
    for task in TASKS:
        data = load(task, "test")
        candidates = [r for r in items if r["dataset"] == task and r["seed"] == 221]
        index = {(r["budget"], r["method"]): r for r in candidates}
        entries = [r for r in table("scores") if r["dataset"] == task]
        require(len(index) == len(entries) == 26, "Missing methods")
        for r in entries:
            record = index[int(r["budget"]), r["method"]]
            pred = score(unpack(record), data.raw) > 0
            confusion = Counter(zip(data.y, pred))
            require(
                len(pred) == int(r["n"]) and len(unpack(record)) == int(r["bytes"]),
                "Missing rows or wrong size",
            )
            tn, fp, fn, tp = [confusion[k] for k in ((0, 0), (0, 1), (1, 0), (1, 1))]
            require(
                [tn, fp, fn, tp] == [int(r[k]) for k in ("tn", "fp", "fn", "tp")],
                "Confusion mismatch",
            )
            require(
                fp + fn == int(r["errors"])
                and abs(0.5 * (tn / (tn + fp) + tp / (fn + tp)) - float(r["ba"])) < 1e-9,
                "Balanced accuracy",
            )
        print(task, "matched", len(candidates), "evaluation rows.")


def check_witnesses(items):
    t = load("optical", "test")
    records = table("witnesses")
    for case in table("box"):
        name = case["method"]
        sample = [r for r in records if r["method"] == name]
        row = np.array([int(r["row"]) for r in sample])
        require(
            len(set(row)) == len(row) == int(case["witness"])
            and row.min() >= 0
            and row.max() < len(t.y),
            "Bad witness indices",
        )
        x = t.raw[row].astype(int)
        y = np.array([[int(s, 17) for s in r["example"]] for r in sample], int)
        require(np.abs(y - x).max() <= 1 and y.shape == x.shape, "Invalid witness set")
        (entry,) = [
            r
            for r in items
            if r["dataset"] == "optical"
            and r["budget"] == 4096
            and r["method"] == name
            and r["seed"] == 221
        ]
        blob = unpack(entry)
        original = score(blob, x) > 0
        revised = score(blob, y) > 0
        require(np.all(revised != original), "Expected a class change")
        require(
            int((original == t.y[row]).sum()) == int(case["broken_correct"]),
            "Initially correct",
        )
        require(
            sum(int(case[k]) for k in ("witness", "stable", "unresolved")) == len(t.y),
            "Stability total",
        )
    print("Verified", len(records), "integer changes against decoded models.")


def check_timings(items):
    main = {r["id"]: r for r in items if r["seed"] == 221 and r["budget"]}
    for name in ("timing", "timing_pinned"):
        entries = table(name)
        require(len(entries) == len(main) * 3, "Benchmark grid")
        require(
            {(int(r["run"]), r["id"]) for r in entries}
            == {(i, m) for i in (1, 2, 3) for m in main},
            "Timing keys",
        )
        for r in entries:
            m = main[r["id"]]
            require(
                r["sha256"] == m["sha256"] and int(r["payload_bytes"]) + 16 == m["bytes"],
                "Timed another file",
            )
            require(
                int(r["rows"]) == {"optical": 1797, "pen": 3498}[m["dataset"]]
                and r["split"] == "test",
                "Unexpected timing split",
            )
            require(r["score_errors"] == r["class_changes"] == "0", "Reference mismatch")
            for key in ("ready", "reload", "validate"):
                require(
                    0 < float(r[key + "_ns_p50"]) <= float(r[key + "_ns_p95"]), "Timing range"
                )
    print("Timing metadata, byte counts and reference scores agree.")


if __name__ == "__main__":
    verify_files()
    items, _, _ = locked(RESULTS)
    check_predictions(items)
    check_witnesses(items)
    check_timings(items)
