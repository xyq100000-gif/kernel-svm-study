"""Recover the compact model or score a 64-column CSV, using only NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np

from .codec import unpack


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, help="New binary file, never overwritten")
    ap.add_argument("--input", type=Path, help="Headerless CSV with 64 pixel counts per row")
    ap.add_argument("--model", type=Path, help="Use a previously exported model")
    args = ap.parse_args()
    path = Path(__file__).resolve().parents[1] / "results/demo.json"
    data = json.loads(path.read_text())
    buf = args.model.read_bytes() if args.model else bytes(data["octets"])
    model = unpack(buf)
    if args.export:
        with args.export.open("xb") as f:
            f.write(buf)
    x = (np.loadtxt(args.input, delimiter=",", ndmin=2) if args.input
         else np.asarray([r["pixels"] for r in data["examples"] if r["kind"] == "first"]))
    if x.shape[1] != 64 or np.any((x < 0) | (x > 16)):
        ap.error("Use 64 values in the range 0 to 16 per example")
    print("row,margin,prediction")
    for i, s in enumerate(model.margin(x)):
        print(f"{i},{s:.7f},{'odd' if s > 0 else 'even'}")


if __name__ == "__main__":
    main()
