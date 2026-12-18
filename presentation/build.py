"""Embed the public result tables in an offline, dependency-free reader."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "presentation"
RESULTS = ROOT / "results"


def read_csv(name):
    def number(x):
        if x is None or x == "":
            return None
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x

    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def payload():
    import base64
    import hashlib

    def entry(dataset):
        prefix = ROOT / "data" / (dataset + ".test.csv")
        raw = bytes(int(n) for line in prefix.read_text(encoding="ascii").splitlines()
                    for n in line.split(","))
        dim, n = (64, 1797) if dataset == "optical" else (16, 3498)
        if len(raw) != n * (dim + 1):
            raise ValueError("Display dataset has unexpected size")
        return dict(count=n, d=dim, raw=base64.b64encode(raw).decode("ascii"))

    records=read_json("portable.json")["models"]
    for item in records:
        raw=base64.b64decode(item["base64"],validate=True)
        if len(raw)!=item["bytes"] or hashlib.sha256(raw).hexdigest()!=item["sha256"]:
            raise ValueError("File integrity check failed")
    witnesses=read_csv("witnesses.csv")
    with (RESULTS / "witnesses.csv").open(encoding="utf-8",newline="") as f:
        for row,source in zip(witnesses,csv.DictReader(f),strict=True):
            row["example"]=source["example"]
    return dict(
        models=records,
        data={name:entry(name) for name in ("optical","pen")},
        dev=read_csv("development.csv"),
        scores=read_csv("scores.csv"),
        review=read_csv("review.csv"),
        pairs=read_csv("pairs.csv"),
        groups=read_csv("subgroups.csv"),
        shifts=read_csv("translations.csv"),
        legacy=read_csv("legacy.csv"),
        challenge=read_csv("alternate_loss.csv"),
        seeds=read_csv("replicas.csv"),
        augment=read_csv("augmentation_test.csv"),
        box=read_csv("box.csv"),
        bounds=read_csv("stability.csv"),
        witnesses=witnesses,
        timing=read_csv("timing_pinned.csv"),
        rawtime=read_csv("timing.csv"),
        seedcheck=read_csv("seedcheck.csv"),
        contrast=read_json("writer_contrast.json"),
        decisions=read_json("selection.json")["choices"],
    )


def build():
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for key, name in [("APP", "views.js"), ("BASE", "common.js"), ("STYLE", "views.css")]:
        html = html.replace("__" + key + "__", (HERE / name).read_text(encoding="utf-8"))
    raw = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = html.replace("__PAYLOAD__", raw.replace("<", "\\u003c"))
    return html.encode("utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write to a new file. Default verifies index.html.")
    out = ap.parse_args().out
    result = build()
    if out is None:
        if result != (ROOT / "index.html").read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit("Viewer differs from index.html")
        print("Offline viewer matches.")
    else:
        with out.open("xb") as f:
            f.write(result)
        print(f"Wrote {len(result)} bytes.")
