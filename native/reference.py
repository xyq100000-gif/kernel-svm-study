"""Optional standard-library score oracle for already validated PAR3 bytes.

The host may expand weights. The deployed C evaluator never does.
"""

import math
import struct

HEADER = struct.Struct("<4sBBBBHHf")


def accounting(blob):
    """Number of stored values and exact bytes, with no host-side padding."""
    _, family, bits, d, maximum, h, o, _ = HEADER.unpack_from(blob)
    width = bits // 8
    if family == 1:
        weights, biases, scales, coefficients = d, 1, 0, 0
    elif family == 2:
        weights, biases, scales, coefficients = h * (d + o), h + o, (h + o if bits == 8 else 0), 0
    else:
        weights, biases, scales, coefficients = h * d, 1, 0, h
    payload = width * weights + 4 * (biases + scales + coefficients)
    if HEADER.size + payload != len(blob):
        raise ValueError("Parameter byte accounting disagrees with the input")
    return dict(
        family=("linear", "mlp", "rbf")[family - 1],
        bits=bits,
        d=d,
        maximum=maximum,
        h=h,
        outputs=o,
        weights_or_centres=weights,
        scales=scales,
        biases=biases,
        coefficients=coefficients,
        payload_bytes=payload,
    )


def predictor(blob):
    """Build a scalar host oracle after the C API has accepted the input."""
    _, family, bits, d, maximum, h, o, gamma = HEADER.unpack_from(blob)
    offset = HEADER.size

    def read(n, kind="f"):
        nonlocal offset
        pack = struct.Struct(f"<{n}{kind}")
        values = pack.unpack_from(blob, offset)
        offset += pack.size
        return values

    def dense(inputs, outputs):
        w = read(inputs * outputs, "b" if bits == 8 else "f")
        scale = read(outputs) if bits == 8 else (1.0,) * outputs
        bias = read(outputs)
        rows = [w[j * inputs : (j + 1) * inputs] for j in range(outputs)]

        def apply(x):
            return [
                b + s * math.fsum(a * v for a, v in zip(row, x))
                for b, s, row in zip(bias, scale, rows)
            ]

        return apply

    if family == 3:
        c = read(d * h, "B" if bits == 8 else "f")
        if bits == 8:
            c = tuple(x / 255 for x in c)
        centres = [c[j * d : (j + 1) * d] for j in range(h)]
        coef = read(h)
        bias = read(1)[0]
    else:
        first = dense(d, h or 1)
        if h:
            last = dense(h, o)
    if offset != len(blob):
        raise ValueError("Trailing data")

    def logsum(x):
        top = max(x)
        return top + math.log(math.fsum(math.exp(v - top) for v in x))

    def score(raw):
        x = [v / maximum for v in raw]
        if family == 3:
            return bias + math.fsum(
                weight * math.exp(-gamma * math.fsum((a - b) ** 2 for a, b in zip(x, centre)))
                for centre, weight in zip(centres, coef)
            )
        y = first(x)
        if h:
            y = last([max(v, 0.0) for v in y])
        return y[0] if o == 1 else logsum(y[1::2]) - logsum(y[::2])

    return score
