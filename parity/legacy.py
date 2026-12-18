"""Read the single committed public KRB1 model from the previous study."""

import base64
import struct

import numpy as np

from .codec import require
from .data import ROOT, sha


def score(raw):
    blob = base64.b64decode((ROOT / "data/legacy.b64").read_bytes().strip(), validate=True)
    require(
        len(blob) == 4056
        and sha(blob) == "9a40356f9b977210807e4020cf7b45646d42565f705e7d39b08647d51473bd28",
        "Unexpected former model",
    )
    require(struct.unpack_from("<4sBBH", blob) == (b"KRB1", 2, 64, 49), "Previous file format")
    a = np.frombuffer(blob, "<f4", offset=8, count=228)
    mean, scale, params, weights, unit = np.split(a, (64, 128, 130, 179))
    z = (raw.astype(np.float32) - mean) / scale
    centres = np.frombuffer(blob, "i1", offset=8 + 4 * len(a)).reshape(49, 64) * unit[:, None]
    delta = (
        np.einsum("ij,ij->i", z, z)[:, None]
        + np.einsum("ij,ij->i", centres, centres)[None, :]
        - 2 * z @ centres.T
    )
    return np.exp(-params[1] * np.maximum(delta, 0)) @ weights + params[0]
