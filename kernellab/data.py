"""Public data only. Never reads a course file or downloads implicitly."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("ionosphere", "banknote", "wdbc")
CHECKS = {
    "ionosphere": "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd",
    "banknote": "50573e4d341c0c211668136a8b83b592b8dda436520785c3cc3d536fe407a157",
}
SHAPES = {"ionosphere": (351, 34), "banknote": (1372, 4), "wdbc": (569, 30)}


def load(name):
    if name == "wdbc":
        x, y = load_breast_cancer(return_X_y=True)
    else:
        raw = (ROOT / "data" / (name + ".csv")).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != CHECKS[name]:
            raise ValueError(f"Unexpected content for {name}")
        table = np.genfromtxt(raw.splitlines(), delimiter=",", dtype=str)
        x = table[:, :-1].astype(float)
        y = (table[:, -1] == ("g" if name == "ionosphere" else "1")).astype(int)
    if x.shape != SHAPES[name] or not np.isfinite(x).all() or set(y) != {0, 1}:
        raise ValueError(f"Bad shape or values for {name}")
    return x, y


def groups(x):
    return np.unique(x, axis=0, return_inverse=True)[1].ravel()


def folds(x, y, n, seed):
    g = groups(x)
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for tr, va in cv.split(x, y, g):
        if np.intersect1d(g[tr], g[va]).size or len(np.unique(y[va])) != 2:
            raise ValueError("Invalid split by feature vector")
        yield tr, va

