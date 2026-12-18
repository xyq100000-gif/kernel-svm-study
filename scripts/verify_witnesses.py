"""Check the optical box witnesses against the real function of the decoded file.

The certificate uses only Python integers after parsing the dyadic coefficients.
This check does not establish robustness of rows with no supplied witness.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from math import factorial
from pathlib import Path
import struct

BITS = 80
ONE = 1 << BITS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dyadic(values):
    """Common integer numerator scale for a collection of binary floats."""
    pairs = [v.as_integer_ratio() for v in values]
    scale = max(d for _, d in pairs)
    return scale, [a * (scale // d) for a, d in pairs]


def negative_exp(a, b):
    """Enclose exp(-64 a/b) on a grid with spacing 2^(-80), for 0 <= a <= b."""
    require(0 <= a <= b, "Taylor reduction failed")
    # The odd and even partial sums of the alternating series enclose exp(-a/b).
    # At step j, s is the numerator over b**j * factorial(j).
    s = power = 1
    for j in range(1, 16):
        power *= -a
        s = s * (j * b) + power
    lower = (s << BITS) // (b**15 * factorial(15))
    s = s * (16 * b) - a * power
    den = b**16 * factorial(16)
    upper = ((s << BITS) + den - 1) // den
    require(0 <= lower <= upper <= ONE, "Invalid exponential interval")
    for _ in range(6):
        lower = (lower * lower) >> BITS
        upper = (upper * upper + ONE - 1) >> BITS
    return lower, upper


def radial(blob, d, h, gamma):
    """Use the byte-valued centres and an exact integer squared distance."""
    require(len(blob) == 20 + h * (d + 4), "Unexpected radial length")
    centres = [list(blob[i : i + d]) for i in range(16, 16 + h * d, d)]
    weights = struct.unpack_from(f"<{h+1}f", blob, 16 + h * d)
    unit, w = dyadic(weights)
    gn, gd = gamma.as_integer_ratio()
    require(0 < gn <= gd, "Check the optical gamma range")
    den = 64 * gd * (16 * 255) ** 2

    def score(x):
        lower = upper = w[-1] * ONE
        for z, coefficient in zip(centres, w[:-1]):
            squared = sum((255 * p - 16 * q) ** 2 for p, q in zip(x, z))
            a, b = negative_exp(gn * squared, den)
            lower += coefficient * (b if coefficient < 0 else a)
            upper += coefficient * (a if coefficient < 0 else b)
        require(lower > 0 or upper < 0, "Insufficient precision to separate score from zero")
        return lower > 0, min(abs(lower), abs(upper)) / (unit * ONE)

    return score


def neural(blob, d, h):
    """Evaluate the binary ReLU network with one common weight denominator."""
    require(len(blob) == 24 + h * (d + 9), "Unexpected neural length")
    q = struct.unpack_from(f"<{h*d}b", blob, 16)
    pos = 16 + h * d
    hidden = struct.unpack_from(f"<{2*h}f", blob, pos)
    v = struct.unpack_from(f"<{h}b", blob, pos + 8 * h)
    output = struct.unpack_from("<2f", blob, pos + 9 * h)
    scale, p = dyadic((*hidden, *output))

    def score(x):
        total = 16 * scale * p[-1]
        for j in range(h):
            dot = sum(a * b for a, b in zip(x, q[j * d : (j + 1) * d]))
            pre = dot * p[j] + 16 * p[h + j]
            total += v[j] * p[-2] * max(0, pre)
        require(total != 0, "Zero decision score")
        return total > 0, abs(total) / (16 * scale * scale)

    return score


def verifier(entry):
    blob = base64.b64decode(entry["base64"], validate=True)
    require(hashlib.sha256(blob).hexdigest() == entry["sha256"], "Model hash")
    magic, kind, bits, d, m, h, o, g = struct.unpack_from("<4sBBBBHHf", blob)
    require(
        (magic, bits, d, m, o) == (b"PAR3", 8, 64, 16, 1) and kind in (2, 3), "Wrong model layout"
    )
    return radial(blob, d, h, g) if kind == 3 else neural(blob, d, h)


def audit(root):
    with (root / "data/optical.test.csv").open(newline="", encoding="utf-8") as source:
        data = [tuple(map(int, row)) for row in csv.reader(source)]
    require(
        len(data) == 1797
        and all(len(r) == 65 and min(r) >= 0 and max(r[:-1]) <= 16 for r in data),
        "Wrong optical panel",
    )
    results = root / "results"
    with (results / "witnesses.csv").open(newline="", encoding="utf-8") as f:
        witnesses = list(csv.DictReader(f))
    with (results / "box.csv").open(newline="", encoding="utf-8") as f:
        summary = {r["method"]: r for r in csv.DictReader(f)}
    entries = json.loads((results / "portable.json").read_text(encoding="utf-8"))["models"]
    for method in ("greedy", "refined", "mlp8"):
        (item,) = [e for e in entries if e["id"] == f"optical-4096-{method}-221"]
        score = verifier(item)
        original = [score(r[:-1]) for r in data]
        seen = set()
        broken = 0
        correct = sum(decision == r[-1] % 2 for (decision, _), r in zip(original, data))
        min_gap = min(gap for _, gap in original)
        for row in witnesses:
            if row["method"] != method:
                continue
            i = int(row["row"])
            require(0 <= i < len(data) and i not in seen, "Duplicate or unknown example")
            seen.add(i)
            x = data[i][:-1]
            z = [int(c, 17) for c in row["example"]]
            require(
                len(z) == 64 and max(abs(a - b) for a, b in zip(x, z)) == 1, "Invalid witness"
            )
            require(sum(a != b for a, b in zip(x, z)) == int(row["touched"]), "Edit count")
            changed, gap = score(z)
            min_gap = min(gap, min_gap)
            require(changed != original[i][0], "Did not change the real decision")
            ok = original[i][0] == data[i][-1] % 2
            require(
                int(row["initial_correct"]) == ok and int(row["digit"]) == data[i][-1],
                "Incorrect label",
            )
            broken += ok
        record = summary[method]
        require(
            (len(seen), correct, broken)
            == tuple(int(record[k]) for k in ("witness", "correct", "broken_correct")),
            "Summary mismatch",
        )
        print(
            method,
            "verified",
            len(seen),
            "flips including",
            broken,
            "initially correct. Robust correct upper count",
            correct - broken,
            "smallest score gap",
            format(min_gap, ".6g"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    audit(parser.parse_args().root)
