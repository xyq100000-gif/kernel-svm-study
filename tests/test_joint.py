"""Checks of the extra optical sign bounds, independent of the evaluation labels."""

from itertools import product
import unittest
import numpy as np

from parity.box import radial_lower, beta, split_check
from parity.codec import decode, radial, neural


def exact_signed(m, Z, v, a0, anchor):
    """Independently evaluate the rescaled signed score on a finite cloud."""
    c, w, b = m.params
    sq = ((a0 - c) ** 2).sum(axis=1)
    factor = w * np.exp(-m.gamma * sq)
    velocity = 2 * m.gamma * (c - a0)
    g = (velocity.T @ np.abs(factor)) / (np.abs(factor).sum() + abs(b) + 1e-30)
    if anchor == "zero":
        g *= 0
    s = Z - a0
    scale = np.exp(m.gamma * (s * s).sum(axis=1) - s @ g)
    score = np.exp(-m.gamma * ((Z[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)) @ w + b
    return v * score * scale


class Quadratic(unittest.TestCase):
    def test_beta(self):
        t = np.linspace(-14, 14, 1001)
        self.assertTrue((np.diff(beta(t)) >= 0).all())
        self.assertAlmostEqual(float(beta(np.zeros(1))[0]), 0.5)
        np.testing.assert_allclose(1 + t + beta(t) * t * t, np.exp(t), atol=1e-9)

    def test_extreme_gamma_must_abstain(self):
        m = decode(radial(np.full((1, 64), 9 / 16), np.array([-10.0]), 1.0, 10000.0))
        x = np.full((1, 64), 8, dtype=int)
        self.assertGreater(m.scores(x)[0], 0)
        self.assertLess(m.scores(x + 1)[0], 0)
        with np.errstate(all="raise"):
            self.assertFalse(split_check(m, x, np.ones(1), depth=1)[0])
        from unittest.mock import patch

        for bad in (np.inf, -np.inf, np.nan):
            with patch("parity.box.radial_lower", return_value=np.full(2, bad)):
                self.assertFalse(split_check(m, x, np.ones(1), depth=1)[0])

    def test_signed_box(self):
        rng = np.random.default_rng(106)
        for bias in (-1.0, 0.0, 1.0):
            for d, mx in ((16, 100), (64, 16)):
                x = rng.integers(0, mx + 1, size=(12, d))
                x[:, 0] = mx
                v = rng.choice([-1.0, 1.0], size=len(x))
                m = decode(radial(rng.random((12, d)), rng.normal(size=12), bias, 0.25))
                for radius in (0, 1, 3):
                    low, high = np.maximum(0, x - radius) / mx, np.minimum(mx, x + radius) / mx
                    for anchor in ("zero", "weighted"):
                        lower = radial_lower(m, x, v, radius, anchor)
                        for j in range(len(x)):
                            f = rng.random((250, d))
                            f[:125] = f[:125] > 0.5
                            z = low[j] + f * (high[j] - low[j])
                            truth = exact_signed(m, z, v[j], (high[j] + low[j]) / 2, anchor)
                            self.assertLessEqual(lower[j], float(truth.min()) + 1e-9)

    def test_branch_against_exhaustion(self):
        # These models depend on four varying coordinates. The remaining
        # optical features are fixed in the direct challenge below.
        rng = np.random.default_rng(13)
        x = rng.integers(0, 17, size=(24, 64))
        delta = np.zeros((81, 64), int)
        delta[:, :4] = np.array(list(product([-1, 0, 1], repeat=4)))
        for j in range(5):
            w = np.zeros((8, 64))
            w[:, :4] = rng.normal(size=(8, 4))
            m = decode(neural(w, rng.normal(size=8), rng.normal(size=(1, 8)), [0.1], 8))
            sign = np.where(m.scores(x) > 0, 1.0, -1.0)
            stable = split_check(m, x, sign, depth=5)
            brute = np.clip(x[:, None, :] + delta, 0, 16)
            changed = (
                (m.scores(brute.reshape(-1, 64)).reshape(len(x), 81) > 0) != (sign > 0)[:, None]
            ).any(axis=1)
            self.assertFalse((stable & changed).any())
