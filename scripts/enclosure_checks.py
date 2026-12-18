"""Small independent challenges for the optional Arb checker."""

import unittest
from unittest.mock import patch
from itertools import product

from enclose import Region, dual, arb, arb_mat, np, ctx, score, orient, verify

ctx.prec = 96


class Enclosures(unittest.TestCase):
    def test_counterexample_survives_bad_proposal(self):
        # At (-1,1) the polynomial is negative. Give it a bogus "factor".
        for r in (np.zeros((2, 2)), np.eye(2) * 500):
            with patch("enclose.np.linalg.cholesky", return_value=r):
                self.assertFalse(dual(arb(1), [arb(1), arb(-1)], arb_mat([[0, 1], [1, 0]])))

    def test_quadratic_grid(self):
        rng = np.random.default_rng(931)
        grid = np.array(list(product(range(-4, 5), repeat=3)), dtype=np.int64)
        ok = 0
        for _ in range(400):
            m = rng.integers(-7, 8, size=(3, 3))
            m += m.T.copy()
            v = rng.integers(-7, 8, size=3)
            c = int(rng.integers(0, 48))
            bound = dual(arb(c), [arb(int(a)) for a in v], arb_mat(m.tolist()))
            if bound:
                ok += 1
                # The exact quadratic value on this grid, times sixteen.
                self.assertGreater(
                    int((16 * c + 4 * (grid @ v) + ((grid @ m) * grid).sum(1)).min()), 0
                )
        self.assertGreater(ok, 15)
        self.assertLess(ok, 390)

    def test_signed_boxes(self):
        x = [8] * 64
        for direction in (-1, 1):
            moving = [arb(9) / 16] * 64
            fixed = [arb(8) / 16] * 64
            model = (arb(1), [moving, fixed], [arb(-direction), arb(direction)], arb(0))
            self.assertEqual(orient(score(model, x)), direction)
            self.assertEqual(orient(score(model, [9] * 64)), -direction)
            with self.assertRaises(ArithmeticError):
                verify(model, x, direction, limit=8)
            safe = (*model[:-1], arb(3 * direction))
            self.assertEqual(verify(safe, x, direction, limit=1), 1)

    def test_face_requires_a_direction(self):
        tiny = arb(1) / 2**90
        with self.assertRaises(ArithmeticError):
            orient(arb(0, tiny))
        # A zero-radius box must preserve the point decision.
        fixed = [arb(0)] * 64
        model = (arb(1), [fixed], [arb(1)], arb(0))
        self.assertTrue(Region(model, fixed, fixed, 1).positive())
        self.assertFalse(Region(model, fixed, fixed, -1).positive())


if __name__ == "__main__":
    unittest.main()
