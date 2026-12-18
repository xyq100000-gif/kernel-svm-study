"""Load each partition separately. The training path never opens an evaluation file."""

import hashlib
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .codec import require

ROOT = Path(__file__).resolve().parents[1]
DIM = {"optical": 64, "pen": 16}
NUM = {"optical": (3823, 1797), "pen": (7494, 3498)}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


@dataclass(frozen=True)
class Data:
    name: str
    raw: np.ndarray
    digits: np.ndarray
    groups: np.ndarray | None
    strokes: np.ndarray | None

    @property
    def x(self):
        return self.raw.astype(float) / (16 if self.name == "optical" else 100)

    @property
    def y(self):
        return self.digits % 2

    def subset(self, i):
        return Data(
            self.name,
            self.raw[i],
            self.digits[i],
            None if self.groups is None else self.groups[i],
            None if self.strokes is None else self.strokes[i],
        )


def load(name, stage):
    require(name in DIM and stage in ("train", "test"), "Unknown task or partition")
    base = ROOT / "data"
    prefix = name + "." + stage + "."
    path = base / (prefix + "csv")
    x = np.loadtxt(path, dtype=np.int64, delimiter=",")
    size = NUM[name][stage == "test"]
    require(
        x.shape == (size, DIM[name] + 1)
        and x.min() >= 0
        and x[:, :-1].max() <= (16 if name == "optical" else 100)
        and set(x[:, -1]) == set(range(10)),
        "Review digit records",
    )
    g = s = None
    if name == "pen":
        g = np.loadtxt(base / (prefix + "groups"), dtype=np.int64)
        s = np.loadtxt(base / (prefix + "strokes"), dtype=np.int64)
        require(
            s.shape == g.shape == (size,)
            and s.min() >= 1
            and set(g) == set(range(30 if stage == "train" else 14))
            and np.bincount(g).max() <= 250,
            "Check trajectory groups",
        )
    return Data(name, x[:, :-1].astype(np.uint8), x[:, -1], g, s)


def folds(data):
    require(len(data.raw) == NUM[data.name][0], "Training rows only")
    seen = np.zeros(len(data.raw), int)
    if data.name == "optical":
        parts = StratifiedKFold(3, shuffle=True, random_state=3071).split(data.raw, data.digits)
    else:
        g = data.groups
        parts = ((np.flatnonzero(g % 3 != j), np.flatnonzero(g % 3 == j)) for j in range(3))
    for a, b in parts:
        require(not np.intersect1d(a, b).size and len(a) + len(b) == len(seen), "Split overlap")
        if data.groups is not None:
            require(not np.intersect1d(data.groups[a], data.groups[b]).size, "Writer overlap")
        seen[b] += 1
        yield a, b
    require(np.all(seen == 1), "Incomplete held-out predictions")


def images(stage):
    require(stage in ("train", "test"), "Unknown optical split")
    raw = bytes.fromhex(
        (ROOT / "data" / ("optical." + stage + ".hex")).read_text(encoding="ascii")
    )
    x = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(-1, 32, 32)
    require(np.array_equal(counts(x), load("optical", stage).raw), "Misaligned images")
    return x


def counts(x):
    return x.reshape(-1, 8, 4, 8, 4).sum(axis=(2, 4)).reshape(-1, 64).astype(np.uint8)


def shifts(x):
    for label, axis, by in [("left", 2, -1), ("right", 2, 1), ("up", 1, -1), ("down", 1, 1)]:
        y = np.roll(x, by, axis=axis)
        if axis == 1:
            y[:, 0 if by == 1 else -1, :] = 0
        else:
            y[:, :, 0 if by == 1 else -1] = 0
        yield label, counts(y)
