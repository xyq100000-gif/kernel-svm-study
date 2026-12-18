import base64
import unittest
from struct import pack
import warnings

import numpy as np

from parity import codec as c
from parity.metrics import pack as describe, unpack


class Codec(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(33)
        self.x = r.integers(0, 101, size=(13, 16), dtype=np.uint8)
        self.a = r.normal(size=(8, 16))
        self.b = r.normal(size=8)
        self.w = r.normal(size=(10, 8))
        self.c = r.normal(size=10)

    def test_complete_file_lengths_and_ten_digit_aggregation(self):
        for bits in (8, 32):
            f = c.neural(self.a, self.b, self.w, self.c, bits)
            self.assertEqual(
                len(f),
                16 + (8 * (16 + 8) + 10 * (8 + 8) if bits == 8 else 4 * (8 * 17 + 10 * 9)),
            )
            m = c.decode(f)
            (a, b), (v, w) = m.params
            logits = np.maximum(self.x / 100 @ a.T + b, 0) @ v.T + w
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            expected = np.log(p[:, 1::2].sum(axis=1) / p[:, ::2].sum(axis=1))
            np.testing.assert_allclose(c.score(f, self.x), expected, rtol=0, atol=1e-12)
            row = describe("pen", 4096, "test", 221, f)
            self.assertEqual(unpack(row), f)
            row["budget"] = len(f) - 1
            with self.assertRaises(ValueError):
                unpack(row)

    def test_dead_and_excessively_small_row(self):
        for v in (0.0, 1e-45, 1e-39):
            a = np.full((1, 16), v)
            f = c.neural(a, [1.0], np.ones((1, 1)), [0.0], 8)
            self.assertEqual(f[16:32], bytes(16))
            self.assertEqual(f[32:36], pack("<f", 1.0))
            np.testing.assert_allclose(c.score(f, self.x), 1.0, rtol=1e-6)

    def test_signed_byte_and_saturation(self):
        a = self.a.copy()
        a[0, 0] = -500
        p = c.neural(a, self.b, self.w, self.c, 8)
        self.assertEqual(p[16], 129)
        with self.assertRaises(ValueError):
            c.decode(p[:16] + bytes([128]) + p[17:])

    def test_radial_identity(self):
        ctr = self.x[:7] / 100
        for bits in (8, 32):
            f = c.radial(ctr, self.b[:7], 0.125, 0.75, bits)
            self.assertEqual(len(f), 20 + 7 * (16 * bits // 8 + 4))
            centres = np.rint(ctr * 255) / 255 if bits == 8 else ctr.astype("<f4").astype(float)
            sq = ((self.x[:, None, :] / 100 - centres) ** 2).sum(axis=2)
            expected = 0.125 + np.exp(-0.75 * sq) @ self.b[:7].astype("<f4")
            np.testing.assert_allclose(c.score(f, self.x), expected, atol=1e-12)

    def test_bad_buffers(self):
        blob = c.linear(np.zeros(16), 0.0)
        self.assertTrue((c.score(blob, self.x) == 0).all())
        for f in (
            blob[:-1],
            blob + b"x",
            blob[1:],
            blob[:4] + bytes([4]) + blob[5:],
            blob[:7] + bytes([99]) + blob[8:],
            blob[:-4] + pack("<f", np.inf),
            blob[:-4] + pack("<f", np.nan),
        ):
            with self.subTest(length=len(f)), self.assertRaises(ValueError):
                c.decode(f)
        for wrong in (
            self.x.astype(float),
            self.x[:, :14],
            self.x.astype(int) - 1 - 100,
            self.x + 101,
        ):
            with self.assertRaises(ValueError):
                c.score(blob, wrong)

    def test_stable_extreme_logits(self):
        z = np.full((2, 10), -10000.0)
        z[0, 1::2] += 3
        z[1, 1::2] -= 8
        np.testing.assert_allclose(c.parity_gap(z), [3, -8], atol=1e-11)
