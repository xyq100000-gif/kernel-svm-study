"""Check branch coverage against exact minima of small piecewise affine maps."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parity.codec import Model
from parity.relu_branch import relu_check


def network(weights, hidden_bias, outgoing, intercept):
    # A maximum of two makes the one-count box around raw 1 equal [0, 1].
    w = np.array(weights, float)
    b = np.array(hidden_bias, float)
    v = np.array([outgoing], float)
    c = np.array([intercept], float)
    return Model(2, 32, w.shape[1], 2, len(w), 1, 0.0, ((w, b), (v, c)))


def square_minimum(planes, v, bias, sign):
    """Exact minimum on the unit square by enumerating all cell vertices."""
    lines = list(planes) + [(1, 0, 0), (1, 0, -1), (0, 1, 0), (0, 1, -1)]
    scores = []
    for (a, b, c), (p, q, r) in combinations(lines, 2):
        determinant = a * q - b * p
        if determinant == 0:
            continue
        x = Fraction(b * r - c * q, determinant)
        y = Fraction(c * p - a * r, determinant)
        if 0 <= x <= 1 and 0 <= y <= 1:
            value = bias + sum(
                weight * max(0, h * x + k * y + m) for (h, k, m), weight in zip(planes, v)
            )
            scores.append(sign * value)
    return min(scores)


class ReluBranchTests(unittest.TestCase):
    def test_need_both_children(self):
        # Equal and opposite uncertain hinges cancel everywhere.
        model = network([[1], [1]], [-0.5, -0.5], [1, -1], 0.125)
        for limit in (1, 2):
            self.assertFalse(relu_check(model, [[1]], [1], node_limit=limit)[0])
        ok, nodes = relu_check(model, [[1]], [1], node_limit=3, return_nodes=True)
        self.assertTrue(ok[0])
        self.assertEqual(nodes[0], 3)

    def test_continuous_dip_between_integer_inputs(self):
        model = network([[1], [-1]], [-0.375, 0.375], [1, 1], -0.0625)
        self.assertTrue((model.scores(np.array([[0], [1], [2]])) > 0).all())
        # At x=3/8 the exact score is negative, despite all integer rows passing.
        self.assertFalse(relu_check(model, [[1]], [1])[0])

    def test_clipping_signs_and_zero_margin(self):
        model = network([[1]], [0.0], [1.0], -0.75)
        inputs = np.array([[0], [1], [2]], dtype=np.uint8)
        self.assertEqual(relu_check(model, inputs, [-1, -1, 1]).tolist(), [True, False, False])
        tie = network([[0]], [0.0], [0.0], 0.0)
        self.assertFalse(relu_check(tie, [[1]], [-1])[0])
        for power, expected in ((-23, True), (-24, False)):
            tiny = network([[0]], [0.0], [0.0], 2.0**power)
            self.assertEqual(bool(relu_check(tiny, [[1]], [1])[0]), expected)

    def test_fractional_vertex_enumeration(self):
        rng = random.Random(721)
        successes = 0
        for _ in range(40):
            planes = [tuple(rng.randint(-4, 4) for _ in range(3)) for j in range(5)]
            v = [rng.randint(-3, 3) for j in planes]
            c = rng.randint(-6, 6)
            model = network([p[:2] for p in planes], [p[2] for p in planes], v, c)
            for sign in (1, -1):
                truth = square_minimum(planes, v, c, sign)
                ok = bool(relu_check(model, [[1, 1]], [sign])[0])
                if ok:
                    self.assertGreater(truth, Fraction(1, 10_000_000))
                    successes += 1
                if truth <= 0:
                    self.assertFalse(ok)
        self.assertGreater(successes, 5)

    def test_solver_result_cannot_force_a_positive_certificate(self):
        model = network([[1]], [-0.5], [1], -0.125)
        bogus = SimpleNamespace(
            success=True,
            x=np.array([1.0, 1.0]),
            ineqlin=SimpleNamespace(marginals=np.array([-1.0e9])),
        )
        for reply in (SimpleNamespace(success=False), bogus):
            with patch("parity.relu_branch.linprog", return_value=reply):
                self.assertFalse(relu_check(model, [[1]], [1])[0])

    def test_reject_malformed_inputs(self):
        valid = network([[1]], [0.0], [1.0], 1.0)
        for bad in (replace(valid, kind=3), replace(valid, outputs=10)):
            with self.assertRaises(ValueError):
                relu_check(bad, [[0]], [1])
        for labels in ([], [0], [[1]], [1, 1]):
            with self.assertRaises(ValueError):
                relu_check(valid, [[0]], labels)
        for bound in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                relu_check(valid, [[0]], [1], node_limit=bound)
        with self.assertRaises(ValueError):
            relu_check(valid, [[3]], [1])
