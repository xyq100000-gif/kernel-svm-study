"""Optional source reconstruction from UCI. Training-only mode never reads the test members."""

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "optical": (
        "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
    ),
    "pen": (
        "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip",
        "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64",
    ),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def get(cache, name, download):
    url, want = ARCHIVES[name]
    path = cache / (name + ".zip")
    if path.is_file():
        raw = path.read_bytes()
    elif download:
        with urlopen(url, timeout=70) as f:
            raw = f.read()
    else:
        raise FileNotFoundError(path)
    require(hashlib.sha256(raw).hexdigest() == want, "Source archive changed")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(raw)
    return ZipFile(BytesIO(raw))


def text(z, member):
    from unlzw3 import unlzw

    return unlzw(z.read(member)).decode("latin1")


def optical(z, stage, table):
    parts = ("tra", "cv", "wdep") if stage == "train" else ("windep",)
    pixels = []
    labels = []
    for part in parts:
        rows = text(z, "optdigits-orig." + part + ".Z").splitlines()
        values = [l.strip() for l in rows if re.fullmatch(r"\s*[0-9]\s*|[01]{32}", l)]
        require(len(values) % 33 == 0, "Optical source layout")
        for j in range(0, len(values), 33):
            labels.append(int(values[j + 32]))
            packed = int("".join(values[j : j + 32]), 2)
            pixels.append(packed.to_bytes(128, byteorder="big").hex())
    raw = bytes.fromhex("".join(pixels))
    x = (
        np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
        .reshape(-1, 8, 4, 8, 4)
        .sum(axis=(2, 4))
        .reshape(-1, 64)
    )
    require(
        np.array_equal(x, table[:, :64]) and np.array_equal(labels, table[:, 64]),
        "Bitmap reconstruction",
    )
    return "\n".join(pixels) + "\n"


def reconstruct_path(segment):
    """Approximate, independent row alignment check. Uses no group information."""
    a = np.array(
        [
            list(map(int, line.split()))
            for line in segment.splitlines()[1:]
            if line.strip() and not line.startswith(".")
        ],
        dtype=float,
    )
    require(a.ndim == 2 and a.shape[1] == 2 and len(a) > 1, "Unexpected coordinates")
    lengths = np.r_[0, np.linalg.norm(np.diff(a, axis=0), axis=1).cumsum()]
    x = np.stack([np.interp(np.linspace(0, lengths[-1], 8), lengths, c) for c in a.T], axis=1)
    require(np.all(np.ptp(x, axis=0) > 0), "Degenerate coordinate spread")
    return (100 * (x - x.min(axis=0)) / np.ptp(x, axis=0)).ravel()


def pen(z, stage, table):
    suffix = "tra" if stage == "train" else "tes"
    raw = text(z, f"pendigits-orig.{suffix}.Z")
    parts = raw.split(".SEGMENT DIGIT")[1:]
    labels = []
    tokens = []
    strokes = []
    keys = set()
    order = {}
    for part in parts:
        links = [line.split() for line in part.splitlines() if line.startswith(".COMMENT")]
        require(len(links) == 1 and len(links[0]) == 4, "Unexpected trajectory metadata")
        _, label, token, ordinal = links[0]
        require(label == part.splitlines()[0].split('"')[1], "Trajectory label")
        labels.append(int(label))
        tokens.append(token)
        order.setdefault(token, []).append(int(ordinal))
        keys.add((token, ordinal))
        strokes.append(part.count(".PEN_DOWN"))
    require(
        all(sorted(v) == list(range(1, len(v) + 1)) for v in order.values()),
        "Unexpected set of group ordinals",
    )
    writers = 30 if stage == "train" else 14
    require(len(keys) == len(table) and len(set(tokens)) == writers, "Group structure")
    require(np.array_equal(labels, table[:, -1]) and min(strokes) > 0, "Sequence mismatch")
    ids = {k: i for i, k in enumerate(dict.fromkeys(tokens))}
    groups = np.array([ids[t] for t in tokens])
    require(np.bincount(groups).max() <= 250, "Unexpected group sizes")
    approximate = np.stack([reconstruct_path(row) for row in parts])
    mae = np.abs(approximate - table[:, :-1]).mean(axis=1)
    require(
        np.median(mae) < 0.6 and np.quantile(mae, 0.99) < 1.5 and mae.max() < 12,
        "Check trajectory alignment",
    )
    print(
        f"{stage} trajectory check | median row MAE {np.median(mae):.4f}, p99 {np.quantile(mae,.99):.4f}, maximum {mae.max():.4f}"
    )
    # This additional source audit was introduced after scoring. A greedy
    # nearest neighbour can assign the same row twice. Ask instead if the
    # given order is recovered by one-to-one matching within each digit.
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    nearest_misses = 0
    for digit in range(10):
        mask = table[:, -1] == digit
        costs = cdist(approximate[mask], table[mask, :-1], metric="cityblock")
        a, b = linear_sum_assignment(costs)
        require(np.array_equal(a, b), "Row order failed one-to-one check")
        nearest_misses += int((costs.argmin(axis=1) != a).sum())
    print(
        f"{stage} one-to-one alignment | {len(table)} matched, {nearest_misses} inconsistent nearest neighbours"
    )
    # These tokens start at one in each file. They are not cross-file identities.
    require(
        set(map(int, tokens)) == set(range(1, writers + 1)), "Unexpected split-local groups"
    )
    require(np.bincount(groups).min() >= 247, "Small group")
    trajectories = {
        tuple(
            tuple(map(int, s.split()))
            for s in part.splitlines()[1:]
            if s.strip() and not s.startswith(".")
        )
        for part in parts
    }
    require(len(trajectories) == len(table), "Repeated raw path within partition")
    return groups, strokes, trajectories


def serial(x):
    return "".join(str(i) + "\n" for i in x)


def build(cache, download, training_only):
    files = {}
    for name in ARCHIVES:
        with get(cache, name, download) as z:
            train_paths = set()
            for stage in (("train",) if training_only else ("train", "test")):
                file = ("optdigits" if name == "optical" else "pendigits") + (
                    ".tra" if stage == "train" else ".tes"
                )
                rows = csv.reader(StringIO(z.read(file).decode("ascii")))
                x = np.array([list(map(int, r)) for r in rows], dtype=int)
                size = {"optical": (3823, 1797, 64, 16), "pen": (7494, 3498, 16, 100)}[name]
                require(
                    x.shape == (size[stage == "test"], size[2] + 1), "Unexpected data shape"
                )
                require(
                    x.min() >= 0 and x[:, :-1].max() <= size[3] and x[:, -1].max() <= 9,
                    "Unexpected data range",
                )
                prefix = name + "." + stage + "."
                files[prefix + "csv"] = "".join(",".join(map(str, r)) + "\n" for r in x)
                if name == "optical":
                    files[prefix + "hex"] = optical(z, stage, x)
                else:
                    g, strokes, trajectories = pen(z, stage, x)
                    if stage == "train":
                        train_paths = trajectories
                    else:
                        require(
                            not train_paths.intersection(trajectories),
                            "Duplicate trajectories across splits",
                        )
                    files[prefix + "groups"] = serial(g)
                    files[prefix + "strokes"] = serial(strokes)
    return {key: v.encode("ascii") for key, v in files.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--training-only", action="store_true")
    ap.add_argument("--out", type=Path, help="New directory instead of comparison")
    args = ap.parse_args()
    if args.cache.resolve().is_relative_to(ROOT):
        ap.error("Keep source archives outside the project")
    items = build(args.cache, args.download, args.training_only)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, raw in items.items():
        if args.out:
            with (args.out / name).open("xb") as f:
                f.write(raw)
        else:
            require((ROOT / "data" / name).read_bytes().replace(b"\r\n", b"\n") == raw, name)
    print("Reconstructed", len(items), "public derivatives.")


if __name__ == "__main__":
    main()
