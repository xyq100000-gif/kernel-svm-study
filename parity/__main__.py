"""Export a parameter file, predict raw digits, or run separated study phases."""

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"


def export(identity, out):
    catalog = json.loads((ROOT / "results/portable.json").read_text(encoding="utf8"))
    additional = json.loads((ROOT / "results/additional.json").read_text(encoding="utf8"))
    entries = catalog["models"] + catalog["controls"] + catalog["replicas"] + additional
    (r,) = [v for v in entries if v["id"] == identity]
    blob = base64.b64decode(r["base64"], validate=True)
    if len(blob) != r["bytes"] or hashlib.sha256(blob).hexdigest() != r["sha256"]:
        raise ValueError("Saved file differs from metadata")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(blob)
    print(f"Saved {len(blob)} bytes | SHA-256 {r['sha256']}")


def predict(model, path):
    import numpy as np
    from .codec import decode

    m = decode(model.read_bytes())
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = []
        for j, row in enumerate(csv.reader(file), 1):
            if len(row) != m.d or not all(
                s.isascii() and s.isdigit() and 0 <= int(s) <= m.maximum for s in row
            ):
                raise ValueError(
                    f"Row {j} must have exactly {m.d} integers from 0 to {m.maximum}"
                )
            rows.append([int(v) for v in row])
    if not rows:
        raise ValueError("Empty input")
    result = csv.writer(sys.stdout, lineterminator="\n")
    result.writerow(["row", "margin", "prediction"])
    for start in range(0, len(rows), 1024):
        mrg = m.scores(np.asarray(rows[start : start + 1024], dtype=np.uint8))
        result.writerows(
            [j, f"{s:.12g}", "odd" if s > 0 else "even"] for j, s in enumerate(mrg, start + 1)
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    cmd = ap.add_subparsers(dest="action", required=True)
    save = cmd.add_parser(
        "export", help="Extract a byte-checked model. Requires only the standard library."
    )
    save.add_argument("--id", required=True)
    save.add_argument("--out", type=Path, required=True)
    infer = cmd.add_parser("predict", help="Score a headerless integer CSV. No label column.")
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--input", type=Path, required=True)
    fit = cmd.add_parser("fit", help="Use only the training partitions")
    test = cmd.add_parser("evaluate", help="Check and evaluate a fitted set")
    for step in [fit, test]:
        step.add_argument("--out", type=Path, required=True, help="New directory")
    test.add_argument("--fit", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    if a.action == "export":
        export(a.id, a.out)
    elif a.action == "predict":
        predict(a.model, a.input)
    elif a.action == "fit":
        from .train import develop

        develop(a.out)
    elif a.action == "evaluate":
        from .evaluate import evaluate
        from .challenges import followups

        evaluate(a.fit, a.out)
        followups(a.out, a.fit)


if __name__ == "__main__":
    main()
