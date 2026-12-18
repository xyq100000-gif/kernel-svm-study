"""Direct challenges for each analytical score enclosure."""

from itertools import product
import unittest

import numpy as np

from parity.codec import decode, linear, neural, radial
from parity.robust import axis_flip, bounds


def models(seed):
    rng = np.random.default_rng(seed)
    for d in [16, 64]:
        yield decode(linear(rng.normal(size=d), -1))
        for bits in (8, 32):
            for outputs in (1, 10):
                params = [
                    rng.normal(size=s) for s in ((11, d), (11,), (outputs, 11), (outputs,))
                ]
                yield decode(neural(*params, bits))
            z = rng.random((17, d))
            yield decode(radial(z, rng.normal(size=17), 0.04, rng.choice([0.1, 1, 2]), bits))


class TestBounds(unittest.TestCase):
    def test_enumerate_four_coordinates(self):
        for seed in range(5):
            for m in models(seed):
                rng = np.random.default_rng(81 + seed)
                x = rng.integers(m.maximum + 1, size=(3, m.d))
                x[:, 0] = 0
                x[:, 1] = m.maximum
                for r in [0, 1, 8, m.maximum]:
                    lo, hi = bounds(m, x, r)
                    variants = np.repeat(x[:, None, :], 81, axis=1)
                    variants[:, :, :4] += np.array(list(product([-r, 0, r], repeat=4)))
                    values = m.scores(np.clip(variants, 0, m.maximum).reshape(-1, m.d)).reshape(
                        3, -1
                    )
                    self.assertTrue(np.all(lo <= values.min(axis=1) + 1e-8))
                    self.assertTrue(np.all(hi >= values.max(axis=1) - 1e-8))
                    if r == 0:
                        np.testing.assert_allclose(hi, lo, atol=1e-8, rtol=0)

    def test_full_box_interior_and_edges(self):
        rng = np.random.default_rng(492)
        for m in models(172):
            x = rng.integers(m.maximum + 1, size=(18, m.d))
            for eps in (1, 3, m.maximum // 2):
                lo, hi = bounds(m, x, eps)
                trial = rng.integers(-eps, eps + 1, size=(len(x), 120, m.d))
                trial[:, 60:] = np.where(trial[:, 60:] >= 0, eps, -eps)
                cases = np.clip(trial + x[:, None, :], 0, m.maximum)
                scores = m.scores(cases.reshape(-1, m.d)).reshape(len(x), -1)
                self.assertTrue(np.all(lo <= scores.min(axis=1) + 1e-8))
                self.assertTrue(np.all(hi >= scores.max(axis=1) - 1e-8))

    def test_exact_axis(self):
        m = decode(linear([1] + [0] * 15, -0.5))
        a = np.full((101, 16), 3, dtype=np.uint8)
        a[:, 0] = np.arange(101)
        expect = np.minimum(
            5, np.where(a[:, 0] > 50, a[:, 0].astype(int) - 50, 51 - a[:, 0].astype(int))
        )
        self.assertTrue(np.array_equal(axis_flip(m, a), expect))


if __name__ == "__main__":
    unittest.main()
