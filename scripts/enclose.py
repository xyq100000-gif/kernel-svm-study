"""Optional independent enclosure of the 4 KiB optical RBF result using Arb.

Only the byte centres and the binary32 head of the stored PAR3 files define
the real function. No class labels, training scripts or screening code enter
the proof. NumPy suggests a matrix factor and a supporting plane. Acceptance
requires strict inequalities checked separately with real ball arithmetic.
"""

from pathlib import Path
import argparse
import base64
import csv
import hashlib
import json
import os
import struct

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from flint import arb, arb_mat, ctx

ROOT = Path(__file__).resolve().parents[1]


def exact(x):
    n, d = float(x).as_integer_ratio()
    q = arb(n) / d
    if not q.is_exact():
        raise ArithmeticError("Expected a point ball")
    return q


def unpack(m):
    raw = base64.b64decode(m["base64"], validate=True)
    if (
        len(raw) != 4032
        or hashlib.sha256(raw).hexdigest() != m["sha256"]
        or struct.unpack_from("<4sBBBBHH", raw) != (b"PAR3", 3, 8, 64, 16, 59, 1)
    ):
        raise ValueError("Unexpected model file")
    g = exact(struct.unpack_from("<f", raw, 12)[0])
    c = [[arb(p) / 255 for p in raw[i : i + 64]] for i in range(16, 16 + 59 * 64, 64)]
    *w, b = map(exact, struct.unpack_from("<60f", raw, 16 + 59 * 64))
    return g, c, w, b


def score(model, row):
    g, c, w, b = model
    x = [arb(int(v)) / 16 for v in row]
    return b + sum(
        k * (-g * sum((p - y) ** 2 for p, y in zip(centre, x))).exp() for centre, k in zip(c, w)
    )


def orient(value):
    if value > 0:
        return 1
    if value < 0:
        return -1
    raise ArithmeticError("Score interval overlaps zero")


def beta(t):
    return t.hypgeom_1f1(1, 3) / 2


def mul(left, rows):
    return (arb_mat([left]) * rows).entries()


def dual(const, linear, Q):
    """Bound z'Qz + linear.z + const from below for z in [-1,1]^p."""
    # Suggestions only. R and u may be *any* finite point values.
    p = len(linear)
    m = np.array([float(x) for x in Q.entries()]).reshape(p, p)
    m = (m + m.T) / 2
    v = np.array([float(x) for x in linear])
    eig = np.linalg.eigvalsh(m)
    lam = min(0.0, eig[0] - 1e-10)
    h = m - lam * np.eye(p)
    l = np.linalg.cholesky(h)
    point = -np.sign(v)
    for _ in range(20):
        point = np.clip(point - (2 * h @ point + v) / (2 * (eig[-1] - lam) + 1e-15), -1, 1)
    u = [exact(t) for t in (point @ l)]
    # Any numerical error when choosing the factor goes into the residual.
    R = arb_mat(l.tolist())
    residual = (Q - R * R.transpose()).tolist()
    lower = const - sum(y * y for y in u)
    lower -= sum(abs(a + 2 * b) for a, b in zip(linear, mul(u, R.transpose())))
    for i, row in enumerate(residual):
        diag = row[i] - sum(abs(v) for j, v in enumerate(row) if j != i)
        lower += min(arb(0), diag.lower())
    return lower > 0


class Region:
    def __init__(self, model, lo, hi, sign):
        gamma, c, w, b = model
        mid = [(l + h) / 2 for l, h in zip(lo, hi)]
        self.J = js = [j for j in range(64) if lo[j] < hi[j]]
        self.r = r = [(hi[j] - lo[j]) / 2 for j in js]
        offsets = [[p - x for p, x in zip(row, mid)] for row in c]
        k = [
            sign * h * (-gamma * sum(x * x for x in delta)).exp()
            for h, delta in zip(w, offsets)
        ]
        self.k = k
        self.b = b * sign
        self.gamma = gamma
        self.centre_score = sum(k) + self.b
        if not js:
            return
        d = sum(map(abs, k)) + abs(b)
        g = [[2 * gamma * delta[j] for j in js] for delta in offsets]
        shift = [t / d for t in mul(list(map(abs, k)), arb_mat(g))]
        self.G = G = [[val - s for val, s in zip(row, shift)] for row in g]
        self.shift = shift
        self.A = A = [[z * f for z, f in zip(v, r)] for v in G]
        self.matrix = arb_mat(A)
        self.a = [z * f for z, f in zip(shift, r)]
        self.diag = [gamma * t * t for t in r]
        self.S = sum(map(abs, self.a)).upper()
        self.T = sum(self.diag).upper()
        self.B = (self.S + self.T).upper()
        self.rho = [sum(map(abs, v)).upper() for v in A]
        self.minus = [beta(-t) for t in self.rho]
        self.plus = [beta(t) for t in self.rho]
        self.zbeta = beta(self.B)

    def positive(self, axis=None, fast=False):
        # axis=None bounds the signed rescaled score. Other calls bound
        # an oriented derivative with respect to an unscaled displacement.
        if not self.J:
            return self.centre_score > 0
        b = self.b
        weights = self.k
        correction = arb(0)
        if axis is not None:
            i, direction = axis
            weights = [k * g[i] * direction for k, g in zip(self.k, self.G)]
            b = -self.b * self.shift[i] * direction
            correction = 2 * self.gamma * self.b * direction * self.r[i]
        # Coefficients may be replaced by lower endpoints because the
        # functions they multiply are positive, including the bias term.
        weights = [w.lower() for w in weights]
        b = b.lower()
        const = sum(weights) + b - abs(correction) * self.B.expm1()
        v = [s - b * a for s, a in zip(mul(weights, self.matrix), self.a)]
        if axis is not None:
            v[i] += correction
        scale = min(b, arb(0)) * self.zbeta * self.B
        coarse = const - sum(map(abs, v)) + min(b, arb(0)) * self.T + scale * self.B
        coarse += sum(w * bp * t * t for w, bp, t in zip(weights, self.plus, self.rho) if w < 0)
        if coarse > 0:
            return True
        if fast:
            return False
        coeff = [w * (bp if w < 0 else bm) for w, bp, bm in zip(weights, self.plus, self.minus)]
        weighted = arb_mat([[q * x for x in row] for row, q in zip(self.A, coeff)])
        Q = weighted.transpose() * self.matrix
        if axis is None:
            const += scale * self.T
        for j, f in enumerate(self.diag):
            Q[j, j] += (b if axis is None else b + scale) * f
        if self.S > 0 and b < 0:
            a = arb_mat([self.a])
            Q += (a.transpose() * a) * (scale / self.S)
        return dual(const, v, Q)

    def face(self, lo, hi):
        directions = mul(self.k, arb_mat(self.G))
        signs = [-1 if t - self.b * s < 0 else 1 for t, s in zip(directions, self.shift)]
        # Cheap oriented checks first. Recompute after fixing coordinates.
        for fast in (True, False):
            fixed = False
            for i, j in enumerate(self.J):
                if self.positive((i, signs[i]), fast):
                    if signs[i] > 0:
                        hi[j] = lo[j]
                    else:
                        lo[j] = hi[j]
                    fixed = True
            if fixed:
                return None
        scores = [
            float(abs(t + s * sum(self.k)) * r)
            for t, s, r in zip(directions, self.shift, self.r)
        ]
        return self.J[int(np.argmax(scores))]


def verify(model, row, sign, limit=256):
    low = [arb(max(0, x - 1)) / 16 for x in row]
    high = [arb(min(16, x + 1)) / 16 for x in row]
    pending = [(low, high)]
    nodes = 0
    while pending:
        if nodes >= limit:
            raise ArithmeticError("Unresolved box")
        lo, hi = pending.pop()
        nodes += 1
        while True:
            region = Region(model, lo, hi, sign)
            if region.positive():
                break
            if not (region.centre_score > 0):
                raise ArithmeticError("Unresolved midpoint")
            column = region.face(lo, hi)
            if column is None:
                continue
            half = (lo[column] + hi[column]) / 2
            if not (half.is_exact() and lo[column] < half and half < hi[column]):
                raise ArithmeticError("Unresolved split")
            left, right = hi.copy(), lo.copy()
            left[column] = right[column] = half
            pending.extend([(lo, left), (right, hi)])
            break
    return nodes


def table(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(method, limit):
    ctx.prec = 96
    manifest = json.loads((ROOT / "results" / "portable.json").read_bytes())
    (rec,) = [m for m in manifest["models"] if m["id"] == f"optical-4096-{method}-221"]
    model = unpack(rec)
    examples = [r for r in table("witnesses") if r["method"] == method]
    claims = {int(w["row"]): [int(s, 17) for s in w["example"]] for w in examples}
    with (ROOT / "data" / "optical.test.csv").open(newline="", encoding="ascii") as f:
        data = [list(map(int, r)) for r in csv.reader(f)]
    if (
        len(data) != 1797
        or len(claims) != len(examples)
        or not set(claims).issubset(range(len(data)))
    ):
        raise ValueError("Unexpected rows")
    good = 0
    correct = 0
    both = 0
    total = 0
    largest = 0
    for i, row in enumerate(data):
        *raw, digit = row
        if len(raw) != 64 or min(raw) < 0 or max(raw) > 16:
            raise ValueError("Input")
        direction = orient(score(model, raw))
        hit = (direction > 0) == (digit % 2 == 1)
        correct += int(hit)
        if i in claims:
            candidate = claims[i]
            if (
                len(candidate) != 64
                or min(candidate) < 0
                or max(candidate) > 16
                or max(abs(q - z) for q, z in zip(raw, candidate)) > 1
                or orient(score(model, candidate)) != -direction
            ):
                raise ArithmeticError(f"Witness rejected at {i}")
        else:
            try:
                n = verify(model, raw, direction, limit)
            except ArithmeticError as e:
                raise ArithmeticError(f"Unable to settle {method} at row {i}") from e
            total += n
            largest = max(largest, n)
            good += 1
            both += int(hit)
    print(
        f"{method} | {good} stable ({both} correct) and {len(claims)} integer flips | {total} nodes | maximum {largest}",
        flush=True,
    )
    (expected,) = [r for r in table("box") if r["method"] == method]
    observed = dict(
        n=len(data),
        stable=good,
        correct=correct,
        stable_correct=both,
        broken_correct=correct - both,
        witness=len(claims),
        unresolved=0,
    )
    if any(v != int(expected[key]) for key, v in observed.items()):
        raise ValueError("Counts differ from the published results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["both", "greedy", "refined"], default="both")
    parser.add_argument(
        "--limit", type=int, default=512, help="Maximum number of subregions per original image"
    )
    args = parser.parse_args()
    for method in (("greedy", "refined") if args.method == "both" else (args.method,)):
        check(method, args.limit)
