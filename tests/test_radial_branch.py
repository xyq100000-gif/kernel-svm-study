"""Check scaled Gaussian bounds against direct sums over continuous grids."""

from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from parity.codec import Model
from parity.radial_branch import _lower, _terms, radial_check


def radial(centres, weights, bias, gamma=1.0):
    c = np.asarray(centres, dtype=float)
    return Model(3, 32, c.shape[1], 2, len(c), 1, gamma, (c, np.array(weights, float), float(bias)))


def direct(model, points):
    centres, weights, bias = model.params
    delta = centres[None, :, :] - points[:, None, :]
    terms = weights * np.exp(-model.gamma * np.sum(delta**2, axis=2))
    gradient = 2 * model.gamma * np.sum(terms[:, :, None] * delta, axis=1)
    return terms.sum(axis=1) + bias, gradient


class RadialBranchTests(unittest.TestCase):
    def test_oriented_derivatives_on_corners_and_interiors(self):
        rng = np.random.default_rng(9723)
        for j in range(24):
            model = radial(
                rng.random((5, 3)),
                rng.normal(size=5),
                (-1.0, 0.0, 1.0)[j % 3],
                float(rng.uniform(0.2, 2.0)),
            )
            low = rng.uniform(0.0, 0.4, 3)
            high = rng.uniform(0.6, 1.0, 3)
            if j % 2:
                high[1] = low[1]
            mid = (low + high) / 2
            points = np.array(list(product(*(np.linspace(a, b, 7) for a, b in zip(low, high)))))
            f, grad = direct(model, points)
            for sign in (-1, 1):
                parts = _terms(model, low, high, sign)
                idx, r, g, shift, k, b = parts
                offset = (points - mid)[:, idx]
                exponent = model.gamma * (offset**2).sum(axis=1) - offset @ shift
                factor = sign * np.exp(exponent)
                # Differentiate the original kernel sum times the positive factor.
                derivative = factor[:, None] * (
                    grad[:, idx] + f[:, None] * (2 * model.gamma * offset - shift)
                )
                direction = np.where(k @ g - b * shift >= 0.0, 1.0, -1.0)
                bound = _lower(model.gamma, parts)[0]
                partial = _lower(model.gamma, parts, derivative=True)
                self.assertGreaterEqual(float(np.min(factor * f - bound)), -1e-10)
                self.assertGreaterEqual(float(np.min(derivative * direction - partial)), -1e-10)
                self.assertTrue(np.all(np.max(abs(offset), axis=0) <= r + 1e-14))

    def test_constant_and_zero_span(self):
        model = radial([[0.5, 0.5]], [1], -0.25)
        x = np.array([[1, 1]], dtype=np.uint8)
        self.assertTrue(radial_check(model, x, [1])[0])
        fixed = np.array([0.5, 0.5])
        endpoint = _terms(model, fixed, fixed, -1)
        self.assertAlmostEqual(_lower(model.gamma, endpoint)[0], -0.75)
        zero = radial([[0.5]], [0.0], 0.0)
        self.assertFalse(radial_check(zero, [[1]], [-1])[0])

    def test_unsigned_zero_and_upper_clipping(self):
        x = np.array([[0], [1], [2]], dtype=np.uint8)
        model = radial([[1.0]], [1.0], -0.5, 10.0)
        signs = np.array([-1, -1, 1])
        a = radial_check(model, x, signs)
        b = radial_check(model, x.astype(np.int32), signs)
        self.assertEqual(a.tolist(), [True, False, False])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(x, [[0], [1], [2]])

    def test_continuous_hole_between_integer_levels(self):
        model = radial([[0.25]], [-1.0], 0.75, 60.0)
        self.assertTrue(np.all(model.scores(np.array([[0], [1], [2]])) > 0))
        self.assertLess(direct(model, np.array([[0.25]]))[0][0], 0.0)
        self.assertFalse(radial_check(model, [[1]], [1])[0])

    def test_monotone_face_and_budget_exhaustion(self):
        face = radial([[1.0, 0.75], [0.5, 0.75], [1.0, 0.5]], [-2.0, 2.0, -1.0], -0.5)
        initial = _lower(face.gamma, _terms(face, np.zeros(2), np.ones(2), -1))
        self.assertLess(initial[0], 0.0)
        self.assertTrue(radial_check(face, [[1, 1]], [-1], node_limit=1)[0])
        split = radial([[1.0, 0.75], [0.0, 0.0], [0.25, 0.25]], [-1.5, 0.0, 2.0], -1.5)
        self.assertFalse(radial_check(split, [[1, 1]], [-1], node_limit=1)[0])
        done, nodes = radial_check(split, [[1, 1]], [-1], return_nodes=True)
        self.assertTrue(done[0])
        self.assertGreater(nodes[0], 1)

    def test_malformed_or_inconclusive_checks(self):
        model = radial([[0.0]], [1.0], 1.0)
        for bad in (replace(model, kind=2), replace(model, outputs=10)):
            with self.assertRaises(ValueError):
                radial_check(bad, [[1]], [1])
        for labels in ([], [0], [[1]], [1, 1]):
            with self.assertRaises(ValueError):
                radial_check(model, [[1]], labels)
        for count in (True, 0, -2, 1.5):
            with self.assertRaises(ValueError):
                radial_check(model, [[1]], [1], node_limit=count)
        with patch("numpy.linalg.cholesky", side_effect=np.linalg.LinAlgError):
            self.assertFalse(radial_check(model, [[1]], [1])[0])

    def test_extreme_parameters_are_deferred(self):
        for model in (radial([[0.0]], [1.0], 1.0, 65.0), radial([[0.0]], [1024.0], 1.0)):
            passed, nodes = radial_check(model, [[1]], [1], return_nodes=True)
            self.assertFalse(passed[0])
            self.assertEqual(nodes[0], 0)
