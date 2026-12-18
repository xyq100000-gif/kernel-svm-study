"""All reported scores are computed from decoded model files."""

import base64
import csv
import json
from pathlib import Path
import numpy as np

from .codec import decode, require
from .data import sha


def metrics(digits, margin):
    digits = np.asarray(digits)
    margin = np.asarray(margin)
    require(
        digits.shape == margin.shape and digits.ndim == 1 and np.isfinite(margin).all(),
        "Scores and labels",
    )
    pred = margin > 0
    y = digits % 2
    hit = pred == y
    require(np.unique(y).size == 2, "Need both parity classes")
    tn, fp, fn, tp = map(int, np.bincount(2 * y + pred, minlength=4))
    rates = [hit[digits == k].mean() for k in np.unique(digits)]
    return dict(
        n=len(y),
        errors=fp + fn,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=float(hit.mean()),
        ba=0.5 * (tn / (tn + fp) + tp / (tp + fn)),
        worst_digit=float(min(rates)),
    )


def pack(name, budget, method, seed, blob):
    model = decode(blob)
    return dict(
        id=f"{name}-{budget}-{method}-{seed}",
        dataset=name,
        budget=budget,
        method=method,
        seed=seed,
        bytes=len(blob),
        width=model.hidden,
        bits=model.bits,
        outputs=model.outputs,
        sha256=sha(blob),
        base64=base64.b64encode(blob).decode("ascii"),
    )


def unpack(entry):
    data = base64.b64decode(entry["base64"], validate=True)
    require(sha(data) == entry["sha256"] and len(data) == entry["bytes"], "File checksum")
    require(entry["budget"] == 0 or 0 < len(data) <= entry["budget"], "File exceeds budget")
    model = decode(data)
    require(
        model.hidden == entry["width"]
        and model.bits == entry["bits"]
        and model.outputs == entry["outputs"],
        "Metadata mismatch",
    )
    return data


def save(path, rows):
    data = list(rows)
    require(bool(data), "No rows to save")
    with Path(path).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        for row in data:
            require(list(row) == list(data[0]), "Inconsistent table schema")
            writer.writerow(
                {k: f"{x:.10f}" if isinstance(x, float) else x for k, x in row.items()}
            )


def dump(path, data):
    with Path(path).open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
