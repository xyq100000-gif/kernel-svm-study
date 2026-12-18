"""Independent checks for the secondary RKHS objective on synthetic data."""

import unittest

import numpy as np
from sklearn.svm import SVC

from parity import codec
from scripts import kernel_followup as experiment


def kernel(x, z, gamma):
    return np.exp(-gamma * np.sum((x[:, None] - z[None, :]) ** 2, axis=2))


def normal_equations(x, z, scores, teacher, strength):
    """Solve for weights and intercept together, without centring columns."""
    g = teacher._gamma
    sv, dual = teacher.support_vectors_, teacher.dual_coef_[0]
    a = np.column_stack((kernel(x, z, g), np.ones(len(x))))
    matrix, rhs = a.T @ a, a.T @ scores
    matrix[:-1, :-1] += strength * kernel(z, z, g) + np.eye(len(z)) * 1e-6
    rhs[:-1] += strength * (kernel(z, sv, g) @ dual)
    params = np.linalg.solve(matrix, rhs)
    w = params[:-1]
    residual = a @ params - scores
    points = np.vstack((z, sv))
    difference = np.r_[w, -dual]
    loss = residual @ residual + 1e-6 * (w @ w)
    loss += strength * (difference @ kernel(points, points, g) @ difference)
    return params, loss / 2


class KernelFollowupTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(97)
        self.raw = rng.integers(0, 101, (40, 16))
        self.x = self.raw / 100
        self.d = np.tile(np.arange(10), 4)
        self.t = SVC(C=3, gamma=0.7).fit(self.x, self.d % 2)
        self.target = np.abs(self.t.decision_function(self.x)).mean() * (2 * (self.d % 2) - 1)

    def test_joint_solve_and_gradient(self):
        t = self.t
        z = 0.25 + 0.5 * self.x[:3]
        for strength in (0.1, 1):
            _, grad, weights, bias = experiment.pilot.geometry_fit(
                z, self.x, self.target, t, strength
            )

            def solve(points):
                return normal_equations(self.x, points, self.target, t, strength)

            np.testing.assert_allclose(np.r_[weights, bias], solve(z)[0], atol=1e-11)
            fd = np.empty_like(grad)
            for index in np.ndindex(z.shape):
                step = np.zeros_like(z)
                step[index] = 1e-5
                fd[index] = (solve(z + step)[1] - solve(z - step)[1]) / 2e-5
            np.testing.assert_allclose(grad, fd, rtol=5e-6, atol=2e-7)

    def test_quantised_refit_and_unsigned_parity(self):
        model = experiment.fit_hard(self.x, self.d.astype(np.uint8), self.t, 140)
        z, w, b, gamma = model
        self.assertEqual(z.shape, (6, 16))
        self.assertEqual(len(codec.radial(*model)), 140)
        self.assertEqual(gamma, float(np.float32(self.t._gamma)))
        np.testing.assert_array_equal(z, np.rint(z * 255) / 255)
        expected, _ = normal_equations(self.x, z, self.target, self.t, 1)
        np.testing.assert_array_equal(np.r_[w, b], expected.astype(np.float32))
        relabelled = experiment.fit_hard(self.x, self.d % 2, self.t, 140)
        self.assertEqual(codec.radial(*model), codec.radial(*relabelled))

    def test_balanced_comparison_uses_pooled_class_counts(self):
        rows = np.array(
            [
                [0, -1, -1, 1],
                [1, 1, -1, 1],
                [1, 1, 1, 1],
                [1, -1, 1, 1],
            ]
        )
        result = experiment.summarise("example", 512, "1+2", [rows[:2], rows[2:]])
        self.assertEqual(result["only_hard_correct"], 1)
        self.assertEqual(result["only_refined_correct"], 1)
        self.assertEqual(result["refined_errors"], result["hard_errors"])
        self.assertAlmostEqual(result["hard_minus_refined_ba"], -1 / 3)
