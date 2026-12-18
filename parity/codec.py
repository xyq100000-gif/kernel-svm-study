"""PAR3 parameter format. All byte counts include preprocessing constants and biases."""

from dataclasses import dataclass
import struct

import numpy as np

HEADER = struct.Struct("<4sBBBBHHf")
MAXIMA = {64: 16, 16: 100}
LIMIT = 1_000_000


def require(test, message):
    if not test:
        raise ValueError(message)


def _valid(a):
    return np.isfinite(a).all() and np.max(np.abs(a), initial=0) <= LIMIT


def _little(a):
    a = np.asarray(a)
    require(_valid(a), "Non-finite or excessive parameter")
    return np.asarray(a, dtype="<f4").tobytes(order="C")


def _header(kind, d, bits, h, o, gamma=0):
    require(
        d in MAXIMA and bits in (8, 32) and 0 <= h <= 4096 and o in (1, 10),
        "Unsupported header",
    )
    return HEADER.pack(b"PAR3", kind, bits, d, MAXIMA[d], h, o, gamma)


def _layer(weights, bias, bits):
    w = np.asarray(weights, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    require(w.ndim == 2 and b.shape == (w.shape[0],), "Inconsistent dense shapes")
    require(_valid(w) and _valid(b), "Invalid coefficients")
    if bits == 32:
        return _little(w) + _little(b)
    peak = np.abs(w).max(axis=1)
    # Flush an entire negligible row if its scale would be subnormal in binary32.
    # The canonical all-zero representation uses scale one, even for a dead unit.
    scale = np.where(peak / 127 >= np.finfo(np.float32).tiny, peak / 127, 1.0)
    require((scale.astype("<f4") > 0).all(), "Scale underflow")
    q = np.rint(w / scale[:, None]).astype(np.int8)
    return q.tobytes(order="C") + _little(scale) + _little(b)


def linear(weights, bias):
    w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
    return _header(1, w.size, 32, 0, 1) + _layer(w, [bias], 32)


def neural(w1, b1, w2, b2, bits):
    h, d = np.shape(w1)
    o, k = np.shape(w2)
    require(k == h and h > 0, "Check hidden width")
    return _header(2, d, bits, h, o) + _layer(w1, b1, bits) + _layer(w2, b2, bits)


def radial(centres, coef, bias, gamma, bits=8):
    c = np.asarray(centres, dtype=np.float64)
    h, d = c.shape
    require(
        h and np.shape(coef) == (h,) and np.ndim(bias) == np.ndim(gamma) == 0,
        "Check radial shapes",
    )
    require(0 < gamma <= 10000 and np.float32(gamma) > 0, "Invalid kernel scale")
    require(np.all((0 <= c) & (c <= 1)), "Centres outside [0,1]")
    block = np.rint(255 * c).astype(np.uint8).tobytes(order="C") if bits == 8 else _little(c)
    return _header(3, d, bits, h, 1, gamma) + block + _little(coef) + _little([bias])


def parity_gap(logits):
    """Log odds of an odd digit when a model predicts all ten logits."""
    require(logits.ndim == 2 and logits.shape[1] == 10, "Need ten logits")
    return np.logaddexp.reduce(logits[:, 1::2], axis=1) - np.logaddexp.reduce(
        logits[:, ::2], axis=1
    )


@dataclass(frozen=True)
class Model:
    kind: int
    bits: int
    d: int
    maximum: int
    hidden: int
    outputs: int
    gamma: float
    params: tuple

    def scores(self, raw):
        x = np.asarray(raw)
        require(
            x.ndim == 2 and x.shape[1] == self.d and x.dtype.kind in "iu",
            "Expected integer input matrix",
        )
        require(np.all((0 <= x) & (x <= self.maximum)), "Digit feature out of range")
        x = x.astype(np.float64) / self.maximum
        if self.kind == 3:
            c, w, b = self.params
            delta = (x * x).sum(axis=1)[:, None] + (c * c).sum(axis=1) - 2 * (x @ c.T)
            return np.exp(-self.gamma * np.maximum(delta, 0)) @ w + b
        for j, (w, b) in enumerate(self.params):
            x = x @ w.T + b
            if j == 0 and self.kind == 2:
                x = np.maximum(x, 0)
        return x[:, 0] if self.outputs == 1 else parity_gap(x)


def decode(blob):
    """Strict reader. The Python reference expands parameters to float64."""
    require(isinstance(blob, bytes) and len(blob) >= HEADER.size, "Invalid model bytes")
    tag, kind, bits, d, m, h, o, gamma = HEADER.unpack_from(blob)
    require(tag == b"PAR3" and d in MAXIMA and m == MAXIMA[d], "Invalid model header")
    require(bits in (8, 32) and h <= 4096 and o in (1, 10), "Unsupported representation")
    if kind == 1:
        require(not h and gamma == 0 and o == 1 and bits == 32, "Invalid linear shape")
    elif kind == 2:
        require(h and gamma == 0, "Invalid neural shape")
    elif kind == 3:
        require(h and o == 1 and 0 < gamma <= 10000, "Invalid kernel shape")
    else:
        raise ValueError("Unknown model type")
    pos = HEADER.size

    def read(n, dtype="<f4"):
        nonlocal pos
        require(pos + n * np.dtype(dtype).itemsize <= len(blob), "Truncated parameter array")
        a = np.frombuffer(blob, dtype=dtype, offset=pos, count=n)
        pos += a.nbytes
        # Reject even a signalling NaN before converting its representation.
        require(np.isfinite(a).all(), "Non-finite parameter")
        a = a.astype(np.float64)
        require(_valid(a), "Invalid parameter")
        return a

    def layer(c, r):
        if bits == 32:
            w = read(c * r).reshape(r, c)
        else:
            w = read(c * r, "i1").reshape(r, c)
            s = read(r)
            require(np.all(s > 0) and np.all(w >= -127), "Invalid signed weights or scale")
            w *= s[:, None]
        return w, read(r)

    if kind == 3:
        a = read(h * d, "u1") / 255 if bits == 8 else read(h * d)
        require(((0 <= a) & (a <= 1)).all(), "Invalid radial centre")
        p = (a.reshape(h, d), read(h), float(read(1)[0]))
    else:
        p = (layer(d, 1),) if kind == 1 else (layer(d, h), layer(h, o))
    require(pos == len(blob), "Trailing data")
    return Model(kind, bits, d, m, h, o, gamma, p)


def score(blob, raw):
    return decode(blob).scores(raw)
