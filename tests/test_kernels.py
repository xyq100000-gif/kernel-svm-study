"""Numerical checks for the RBF student, using synthetic examples only."""

import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC

from parity import codec
from parity import kernels as k


def literal_rbf(x, z, gamma):
    return np.exp(-gamma * np.sum((x[:, None, :] - z[None, :, :]) ** 2, axis=2))


def model_loss(x, model, target):
    z, w, b, gamma = model
    w = w.astype(float)
    residual = literal_rbf(x, z, gamma) @ w + b - target
    return residual @ residual + k.RIDGE * (w @ w)


class AlgebraTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(72)
        self.x = r.uniform(size=(38, 5))
        self.z = r.uniform(0.1, 0.9, size=(4, 5))
        self.t = r.normal(size=len(self.x))

    def test_kernel_against_explicit_subtraction(self):
        expected = literal_rbf(self.x, self.z, 1.3)
        np.testing.assert_allclose(k._rbf(self.x, self.z, 1.3), expected, rtol=1e-12)

    def test_ols_against_brute_force_refits(self):
        features = k._rbf(self.x, self.x[:11], 1.4)
        selected = []
        for _ in range(7):
            losses = []
            for i in range(features.shape[1]):
                if i in selected:
                    losses.append(np.inf)
                    continue
                design = np.column_stack((np.ones(len(self.x)), features[:, selected + [i]]))
                w = np.linalg.lstsq(design, self.t, rcond=None)[0]
                losses.append(np.linalg.norm(design @ w - self.t))
            selected.append(int(np.argmin(losses)))
        self.assertEqual(selected, k._ols_order(features, self.t, 7))
        duplicated = np.column_stack((features[:, 0], features[:, 0], np.ones(len(self.x))))
        self.assertEqual(k._ols_order(duplicated, self.t, 3), [0])

    def test_unpenalised_intercept_against_augmented_least_squares(self):
        a = literal_rbf(self.x, self.z, 0.7)
        size = len(self.z)
        design = np.vstack(
            (
                np.column_stack((a, np.ones(len(a)))),
                np.c_[np.sqrt(k.RIDGE) * np.eye(size), np.zeros(size)],
            )
        )
        solution = np.linalg.lstsq(design, np.r_[self.t, np.zeros(size)], rcond=None)[0]
        w, b = k._ridge(self.x, self.z, 0.7, self.t, k.RIDGE)
        np.testing.assert_allclose(np.r_[w, b], solution, rtol=1e-10, atol=1e-10)

    def test_profiled_gradient_against_independent_loss(self):
        gamma = 0.9

        def half_loss(z):
            w, b = k._ridge(self.x, z, gamma, self.t, k.RIDGE)
            return model_loss(self.x, (z, w, b, gamma), self.t) / 2

        value, grad = k._profile(self.z, self.x, self.t, gamma)
        constant = np.sum((self.t - self.t.mean()) ** 2) / 2
        self.assertAlmostEqual(value + constant, half_loss(self.z), places=10)
        fd = np.empty_like(grad)
        for index in np.ndindex(self.z.shape):
            step = np.zeros_like(self.z)
            step[index] = 1e-5
            fd[index] = (half_loss(self.z + step) - half_loss(self.z - step)) / 2e-5
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-7)


class TeacherTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(333)
        self.raw = rng.integers(0, 101, size=(60, 16))
        self.x = self.raw / 100
        self.d = np.tile(np.arange(10), 6)

    def test_fold_local_variance_and_selection(self):
        x, y = self.x, self.d
        groups = np.repeat(np.arange(6), 10)
        for g in (None, groups):
            if g is None:
                splits = list(StratifiedKFold(3, shuffle=True, random_state=221).split(x, y))
            else:
                splits = list(GroupKFold(3).split(x, y, g))
            scores = {}
            for c in (2, 10, 50):
                for width in (0.5, 1.0, 2.0):
                    correct = 0
                    for tr, va in splits:
                        gamma = float(np.float32(width / np.sum(np.var(x[tr], axis=0))))
                        svc = SVC(C=c, gamma=gamma, tol=1e-4).fit(x[tr], y[tr] % 2)
                        correct += int(np.sum(svc.predict(x[va]) == y[va] % 2))
                    scores[c, width] = correct
            teacher = k.fit_teacher(x, y, g)
            self.assertEqual(teacher.selection_counts_, scores)
            expected = min(scores, key=lambda pair: (-scores[pair], *pair))
            self.assertEqual((teacher.C, teacher.scale_multiplier_), expected)

    def test_expansion_and_direct_encoding(self):
        t = k.fit_teacher(self.x, self.d)
        sv, w, b = t.support_vectors_, t.dual_coef_[0], t.intercept_[0]
        query = 1 - self.x
        expanded = literal_rbf(query, sv, t._gamma) @ w + b
        np.testing.assert_allclose(t.decision_function(query), expanded, atol=1e-11)
        blob = codec.radial(*k.direct_teacher(t))
        self.assertEqual(blob, codec.radial(sv, w, b, t._gamma, bits=8))
        self.assertEqual(len(blob), 20 + 20 * len(sv))

    def test_unusable_folds_and_inputs(self):
        for bad in (
            np.full_like(self.x, np.nan),
            self.x + 2,
            self.x[:, :0],
            np.zeros_like(self.x),
        ):
            with self.assertRaises(ValueError):
                k.fit_teacher(bad, self.d)
        for wrong in (self.d[:-1], self.d + 10, self.d.astype(float), self.d % 2 * 2):
            with self.assertRaises(ValueError):
                k.fit_teacher(self.x, wrong)
        with self.assertRaises(ValueError):
            k.fit_teacher(self.x, self.d, groups=self.d % 2)


class StudentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.raw = rng.integers(0, 101, size=(60, 16))
        self.x = self.raw / 100
        self.d = np.tile(np.arange(10), 6)
        self.t = SVC(gamma=0.5, C=2).fit(self.x, self.d % 2)

    def test_students_use_same_budget_and_encoded_loss(self):
        x, d, t = self.x, self.d, self.t
        before = x.copy()
        budget = 20 + 7 * 20 + 19
        models = k.fit_variants(x, d, t, budget)
        np.testing.assert_array_equal(x, before)
        self.assertEqual(set(models), {"uniform", "greedy", "refined"})
        target = t.decision_function(x)
        for model in models.values():
            z, w, b, gamma = model
            self.assertEqual(z.shape, (7, 16))
            self.assertEqual(w.dtype, np.float32)
            self.assertEqual(gamma, t._gamma)
            self.assertTrue(((z >= 0) & (z <= 1)).all())
            np.testing.assert_array_equal(z, np.rint(z * 255) / 255)
            blob = codec.radial(*model)
            self.assertEqual(len(blob), 20 + 7 * 20)
            np.testing.assert_allclose(
                codec.score(blob, self.raw), literal_rbf(x, z, gamma) @ w + b, atol=1e-10
            )
        self.assertLessEqual(
            model_loss(x, models["refined"], target),
            model_loss(x, models["greedy"], target) + 1e-9,
        )

    def test_full_dictionary_and_seed_roles(self):
        x, d, t = self.x, self.d, self.t
        with patch.object(k, "_refine", side_effect=lambda z, *_: z):
            full = k.fit_variants(x, d, t, 4096)
            self.assertEqual(codec.radial(*full["uniform"]), codec.radial(*full["greedy"]))
            self.assertEqual(len(full["greedy"][0]), len(t.support_))
            a = k.fit_variants(x, d, t, 160, seed=221)
            b = k.fit_variants(x, d, t, 160, seed=222)
        self.assertNotEqual(codec.radial(*a["uniform"]), codec.radial(*b["uniform"]))
        self.assertEqual(codec.radial(*a["greedy"]), codec.radial(*b["greedy"]))

    def test_poor_refinement_is_rejected(self):
        with patch.object(k, "_refine", side_effect=lambda z, *_: np.zeros_like(z)):
            fit = k.fit_variants(self.x, self.d, self.t, 160)
        self.assertEqual(codec.radial(*fit["greedy"]), codec.radial(*fit["refined"]))

    def test_capacity_formula_on_both_input_widths(self):
        rng = np.random.default_rng(88)
        digits = np.tile(np.arange(10), 24)
        for d, limits in ((16, (50, 101, 203)), (64, (14, 29, 59))):
            x = rng.uniform(size=(len(digits), d))
            teacher = SVC(C=0.01, gamma=0.8).fit(x, digits % 2)
            with patch.object(k, "_refine", side_effect=lambda z, *_: z):
                for budget, expected in zip((1024, 2048, 4096), limits):
                    models = k.fit_variants(x, digits, teacher, budget)
                    for model in models.values():
                        self.assertEqual(len(model[0]), expected)
                        self.assertLessEqual(len(codec.radial(*model)), budget)

    def test_bad_budget(self):
        for budget in (39, True, 150.0):
            with self.assertRaises(ValueError):
                k.fit_variants(self.x, self.d, self.t, budget)
