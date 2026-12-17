"""Apply the fixed 4 KiB rule to odd vs even digits, split by the original writers."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

from .codec import FORMATS, pack, unpack
from .data import ROOT, folds
from .models import measures, refit, select_params
from .reduction import reduced_scores
from .study import save


def training():
    raw = (ROOT / "data/digits.train").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != "e5c923daeaa6bf19d2b381c4b8b13b0820f15e05d7d5b5340269f5223bdf52db":
        raise ValueError("Unexpected digits file")
    data = np.asarray([[int(ch, 17) for ch in line] for line in raw.decode("ascii").splitlines()])
    return data[:, :-1].astype(float), data[:, -1] % 2


def run(out):
    x, y = training()
    splits = list(folds(x, y, 3, 5391))
    models, sizes, params = {}, {}, {}
    for name in ("linear", "rbf"):
        params[name] = select_params(x, y, name, splits, 90100)
        print("Transfer model", name, params[name], flush=True)
        model = refit(x, y, name, params[name], 90100).score
        models[name] = model
        sizes[name] = len(pack(model, "f64")) if name == "rbf" else model.nbytes
    teacher = models["rbf"]
    for j in range(6):
        method = "greedy" if j == 0 else "random"
        for _, fmt, fit in reduced_scores(x, teacher, [4], method, 220+j, FORMATS):
            key = f"{method}{j}_{fmt}"
            buf = pack(fit, fmt)
            if len(buf) > 4096:
                raise ArithmeticError("Transfer file too large")
            sizes[key] = len(buf)
            models[key] = unpack(buf)
            if fmt == "q8" and j == 0:
                compact = buf
                dense = pack(fit, "f32")
                sizes["matched_f32"] = len(dense)
                models["matched_f32"] = unpack(dense)

    # No test examples or labels have entered any fit above.
    xv, labels = load_digits(return_X_y=True)
    yv = labels % 2
    overlap = len(set(map(tuple, xv)).intersection(map(tuple, x)))
    base = teacher.margin(xv) > 0
    rows = []
    for name, model in models.items():
        pred = model.margin(xv) > 0
        g, c, val = params["linear" if name == "linear" else "rbf"]
        rows.append(dict(name=name, mult=g, cost=c, centres=len(model.basis),
                         bytes=sizes[name], ntrain=len(x), ntest=len(xv), overlap=overlap,
                         disagree=int((base != pred).sum()), **measures(yv, pred)))
    save(out / "transfer.csv", rows)
    reduced = models["greedy0_q8"].margin(xv)
    tiny = reduced > 0
    same = models["matched_f32"].margin(xv) > 0
    linear = models["linear"].margin(xv) > 0
    by_digit, examples = [], []
    for k in range(10):
        mask = labels == k
        by_digit.append(dict(digit=k, n=int(mask.sum()),
                             linear_errors=int(np.sum((linear != yv) & mask)),
                             rbf_errors=int(np.sum((base != yv) & mask)),
                             compact_errors=int(np.sum((tiny != yv) & mask)),
                             encoding_changes=int(np.sum((same != tiny) & mask)),
                             lost_to_linear=int(np.sum((linear == yv) & (tiny != yv) & mask)),
                             gained_vs_linear=int(np.sum((linear != yv) & (tiny == yv) & mask)),
                             lost_to_rbf=int(np.sum((base == yv) & (tiny != yv) & mask)),
                             gained_vs_rbf=int(np.sum((base != yv) & (tiny == yv) & mask))))
        for kind, keep in (("first", mask), ("error", mask & (tiny != yv))):
            if keep.any():
                i = np.flatnonzero(keep)[0]
                examples.append(dict(kind=kind, digit=k, pixels=xv[i].astype(int).tolist(),
                                     margin=round(float(reduced[i]), 6)))
    save(out / "digits.csv", by_digit)
    payload = dict(schema="KRB1", octets=list(compact), examples=examples)
    (out / "demo.json").write_bytes((json.dumps(payload, separators=(",", ":")) + "\n").encode())



if __name__ == "__main__":
    import argparse
    from threadpoolctl import threadpool_limits

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    with threadpool_limits(1):
        run(ap.parse_args().out)

