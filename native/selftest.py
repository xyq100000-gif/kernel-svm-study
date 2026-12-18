"""Known-answer and malformed-byte checks. No data files or numerical packages."""

import ctypes as ct
import math
import struct

if __package__:
    from .reference import HEADER
else:
    from reference import HEADER


def put(blob, position, field):
    return blob[:position] + field + blob[position + len(field) :]


def floats(*values):
    return struct.pack(f"<{len(values)}f", *values)


def dense(w, bias, bits):
    if bits == 32:
        return floats(*w) + floats(*bias)
    return bytes(int(2 * x) % 256 for x in w) + floats(*([0.5] * len(bias))) + floats(*bias)


def examples(d, maximum):
    # The two active halves of ReLU(x)-ReLU(-x) exercise both signs.
    for bits in (8, 32):
        for outputs in (1, 10):
            head = HEADER.pack(b"PAR3", 2, bits, d, maximum, 2, outputs, 0.0)
            first = dense([1] * d + [-1] * d, [-d / 4, d / 4], bits)
            if outputs == 1:
                second = dense([2, -2], [0.125], bits)
                expected = [-d / 2 + 0.125, 1.5 * d + 0.125]
            else:
                second = dense([0, 0, 1, -1] * 5, [1000, 1001] * 5, bits)
                expected = [1 - d / 4, 1 + 3 * d / 4]
            yield head + first + second, expected
        head = HEADER.pack(b"PAR3", 3, bits, d, maximum, 2, 1, 1.0)
        centres = bytes([0] * d + [255] * d) if bits == 8 else floats(*([0] * d + [1] * d))
        yield head + centres + floats(1, -1, 0), [1 - math.exp(-d), math.exp(-d) - 1]
    yield HEADER.pack(b"PAR3", 1, 32, d, maximum, 0, 1, 0.0) + floats(*([1] * d), -d / 2), [
        -d / 2,
        d / 2,
    ]


def corrupt(blob):
    _, kind, bits, d, _, h, out, _ = HEADER.unpack_from(blob)
    for n in range(len(blob)):
        yield blob[:n]
    yield blob + b"\0"
    for pos, field in (
        (0, b"X"),
        (4, b"\0"),
        (5, b"\x10"),
        (6, b"\x0f"),
        (7, b"\0"),
        (8, b"\xff\xff"),
        (10, b"\x02\0"),
        (12, floats(float("nan"))),
    ):
        yield put(blob, pos, field)
    yield put(blob, 12, floats(10001 if kind == 3 else 1))
    yield put(blob, 8, b"\x01\0" if kind == 1 else b"\0\0")
    for v in (float("inf"), float("-inf"), float("nan"), 1_000_001):
        yield put(blob, len(blob) - 4, floats(v))
    if kind == 3:
        yield put(blob, 12, floats(0))
        yield put(blob, 12, floats(-1))
        if bits == 32:
            for value in (-0.01, 1.01, float("nan")):
                yield put(blob, 16, floats(value))
    elif bits == 8:
        first_scale = 16 + h * d
        second = first_scale + 8 * h
        for i in (16, second):
            yield put(blob, i, b"\x80")
        for i in (first_scale, second + h * out):
            for value in (0, -1, float("nan"), 1_000_001):
                yield put(blob, i, floats(value))
    elif bits == 32:
        yield put(blob, 16, floats(-1_000_001))
        yield put(blob, 16, b"\x01\x00\x80\x7f")


def check(ok):
    if not ok:
        raise ArithmeticError("Native synthetic or rejection check failed")


def run(dll, view_type):
    invalid = 0
    good = 0
    view = view_type()
    check(dll.bench_load(None, None, 0) != 0)
    check(dll.bench_load(view, None, 16) != 0)
    for d, limit in ((64, 16), (16, 100)):
        for blob, expected in examples(d, limit):
            buf = ct.create_string_buffer(b"\0" + blob)
            check(dll.bench_load(view, ct.byref(buf, 1), len(blob)) == 0)
            check(view.length == len(blob))
            raw = bytes(d) + bytes([limit]) * d
            out = (ct.c_double * 2)()
            for reload in (0, 1):
                check(dll.bench_run(view, raw, 2, d, out, reload) == 0)
                check(all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(out, expected)))
            out[0] = 123.0
            for row, width in ((bytes([limit + 1]) + bytes(d - 1), d), (raw, d - 1), (None, d)):
                check(dll.bench_run(view, row, 1, width, out, 0) != 0 and out[0] == 123.0)
            good += 1
            for damaged in corrupt(blob):
                check(dll.bench_load(view, damaged, len(damaged)) != 0)
                check(view.bytes is None and view.length == 0)
                invalid += 1
            check(dll.bench_run(view, raw, 1, d, out, 0) != 0)
    # A model at the width limit exceeds the experimental size budgets.
    large = HEADER.pack(b"PAR3", 2, 32, 64, 16, 4096, 10, 0.0) + bytes(4 * (4096 * 65 + 4097 * 10))
    check(dll.bench_load(view, large, len(large)) == 0)
    check(dll.bench_run(view, bytes(64), 1, 64, out, 0) == 0 and out[0] == 0.0)
    print(f"Passed {good} layout cases, a width-4096 tie, and {invalid:,} invalid models.")
