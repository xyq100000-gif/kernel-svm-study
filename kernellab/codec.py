"""Fixed-layout little-endian files for RBF scores, including compact centres."""
import struct

import numpy as np

from .portable import Score

HEADER = struct.Struct("<4sBBH")
FORMATS = ("f64", "f32", "q8")


def layout(d, fmt):
    if fmt not in FORMATS or not 1 <= d <= 255:
        raise ValueError("Invalid format or input width")
    item = 8 if fmt == "f64" else 4
    fixed = HEADER.size + (2 * d + 2) * item
    per = d + 8 if fmt == "q8" else (d + 1) * item
    return fixed, per


def fits(d, cap_kib, fmt):
    fixed, per = layout(d, fmt)
    return min(65535, (int(cap_kib * 1024) - fixed) // per)


def pack(model, fmt):
    if model.method != "rbf":
        raise ValueError("Expected an RBF score")
    n, d = model.basis.shape
    fixed, per = layout(d, fmt)
    if n > 65535:
        raise ValueError("Too many centres")
    hdr = HEADER.pack(b"KRB1", FORMATS.index(fmt), d, n)
    dtype = "<f8" if fmt == "f64" else "<f4"
    first = np.concatenate((model.mean, model.scale, model.params, model.coef)).astype(dtype).tobytes()
    if fmt == "q8":
        scales = np.maximum(np.max(abs(model.basis), axis=1) / 127, 1e-30).astype("<f4")
        codes = np.rint(model.basis / scales[:, None]).clip(-127, 127).astype("i1")
        basis = scales.tobytes() + codes.tobytes()
    else:
        basis = model.basis.astype(dtype).tobytes()
    result = hdr + first + basis
    if len(result) != fixed + per * n:
        raise ArithmeticError("Inconsistent byte count")
    return result


def unpack(buf):
    if len(buf) < HEADER.size:
        raise ValueError("Short header")
    magic, code, d, n = HEADER.unpack_from(buf)
    if magic != b"KRB1" or code >= len(FORMATS) or not n:
        raise ValueError("Invalid header")
    fmt = FORMATS[code]
    fixed, per = layout(d, fmt)
    if len(buf) != fixed + per * n:
        raise ValueError("File length does not match header")
    dtype = "<f8" if fmt == "f64" else "<f4"
    count = 2 * d + 2 + n
    prefix = np.frombuffer(buf, dtype=dtype, count=count, offset=HEADER.size).astype(
        np.float64 if fmt == "f64" else np.float32)
    mean, scale, params, coef = np.split(prefix, (d, 2*d, 2*d + 2))
    pos = HEADER.size + prefix.nbytes
    if fmt == "q8":
        scales = np.frombuffer(buf, dtype="<f4", count=n, offset=pos)
        if np.any(scales <= 0):
            raise ValueError("Invalid centre scale")
        basis = np.frombuffer(buf, dtype="i1", offset=pos + 4*n).reshape(n, d) * scales[:, None]
    else:
        basis = np.frombuffer(buf, dtype=dtype, offset=pos).reshape(n, d).astype(prefix.dtype)
    return Score("rbf", mean, scale, basis, coef, params)

