"""Small formula, leakage, budgeting and deployment checks."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel

from kernellab.codec import FORMATS, fits, pack, unpack
from kernellab.data import ROOT, TASKS, folds, groups, load
from kernellab.models import Kernel, NAMES, choose, fit_candidates, measures
from kernellab.portable import Score, fourier, rbf
from kernellab.reduction import candidate_order, reduced_scores
from kernellab.transfer import training


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = load("ionosphere")
        cls.tr, cls.te = next(folds(cls.x, cls.y, 5, 801))
        cls.xx, cls.yy = cls.x[cls.tr], cls.y[cls.tr]
        cls.fs = fit_candidates(cls.xx, cls.yy, list(folds(cls.xx, cls.yy, 3, 4071)), 73000)
        cls.teacher = cls.fs[1].score

    def test_duplicates(self):
        for task, distinct in zip(TASKS, (350, 1348, 569)):
            x, y = load(task)
            self.assertEqual(len(set(groups(x))), distinct)
            self.assertEqual(sorted(np.concatenate([v for _, v in folds(x, y, 5, 801)])), list(range(len(x))))

    def test_nested_groups_do_not_cross(self):
        for task in TASKS:
            x, y = load(task)
            g = groups(x)
            for i, (tr, te) in enumerate(folds(x, y, 5, 801)):
                for a, b in folds(x[tr], y[tr], 3, i + 4071):
                    self.assertTrue(set(g[tr[a]]).isdisjoint(g[tr[b]]))
                    self.assertTrue(set(g[tr]).isdisjoint(g[te]))

    def test_held_out_perturbation(self):
        x, y = self.x.copy(), self.y.copy()
        x[self.te] *= 2e4
        y[self.te] = 1 - y[self.te]
        a = self.tr
        fs = fit_candidates(x[a], y[a], list(folds(x[a], y[a], 3, 4071)), 73000)
        for orig, now in zip(self.fs, fs):
            self.assertEqual(orig.validation, now.validation)
            for l, r in zip(orig.score.arrays(), now.score.arrays()):
                assert_array_equal(l, r)
            assert_allclose(now.score.mean, self.xx.mean(0))

    def test_rbf_formula(self):
        assert_allclose(rbf(self.xx, self.x, .3), rbf_kernel(self.xx, self.x, gamma=.3), atol=1e-12)

    def test_fourier_identity(self):
        z = np.random.default_rng(5).normal(size=(22, self.xx.shape[1]))
        x = self.xx[:3]
        phi = fourier(x, z)
        exact = np.cos((x[:, None] - x[None, :]) @ z.T).mean(axis=2)
        assert_allclose(phi @ phi.T, exact, atol=1e-13)

    def test_nystrom_pseudoinverse(self):
        k = Kernel(self.xx, "nystrom64", 1, 0)
        b = rbf(k.train, k.nodes, k.gamma)
        w = rbf(k.nodes, k.nodes, k.gamma)
        assert_allclose(k.gram, b @ np.linalg.pinv(w, rcond=1e-10) @ b.T, atol=1e-7)

    def test_holdout_compression_parity(self):
        for name in NAMES:
            k = Kernel(self.xx, name, 1, 2)
            self.assertTrue(np.allclose(k.norm.mean_, self.xx.mean(0)))
            fit = k.fit(self.yy, 1.)
            xv = self.x[self.te]
            expected = fit.decision_function(k.cross(xv))
            assert_allclose(expected, k.compress(fit).margin(xv), atol=1e-7)

    def test_metric(self):
        pred = self.xx[:, 0] > 0
        self.assertAlmostEqual(measures(self.yy, pred)["ba"], balanced_accuracy_score(self.yy, pred))

    def test_cap(self):
        for bits in (32, 64):
            for cap in (1, 2, 4, 8, 20, 96):
                for slack in (0., .01, .02):
                    fit = choose(self.fs, cap, slack, bits)
                    eligible = [r for r in self.fs if r.score.nbytes * bits / 64 <= cap * 1024]
                    cut = max(r.validation for r in eligible) - slack
                    small = min(r.score.nbytes for r in eligible if r.validation + 1e-12 >= cut)
                    self.assertGreaterEqual(fit.validation + 1e-12, cut)
                    self.assertEqual(fit.score.nbytes, small)
        with self.assertRaises(ValueError):
            choose(self.fs, 0)

    def test_no_pickle_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            for f in self.fs:
                path = Path(t) / f.name
                f.score.save(path)
                new = Score.load(path)
                assert_array_equal(f.score.margin(self.xx), new.margin(self.xx))
                with self.assertRaises(FileExistsError):
                    f.score.save(path)

    def test_invalid_scores(self):
        for xx in (self.xx[:, :-1], self.xx[0], np.full_like(self.xx, np.nan)):
            with self.assertRaises(ValueError):
                self.teacher.margin(xx)

    def test_capacity_and_length(self):
        self.assertEqual(fits(64, 4, "q8"), 49)
        self.assertEqual(fits(34, 4, "f64"), 12)
        for b, fmt, model in reduced_scores(self.xx, self.teacher, [1, 2, 4, 8, 16], "greedy", formats=FORMATS):
            raw = pack(model, fmt)
            self.assertLessEqual(len(raw), 1024 * b)
            self.assertLessEqual(len(model.basis), fits(self.xx.shape[1], b, fmt))
            if fmt == "f64":
                assert_allclose(unpack(raw).margin(self.xx), model.margin(self.xx), atol=1e-12)

    def test_oversized_budget_keeps_teacher(self):
        result = next(reduced_scores(self.xx, self.teacher, [128], "greedy"))[2]
        assert_array_equal(self.teacher.margin(self.xx), result.margin(self.xx))

    def test_truncated_or_bad_model(self):
        buf = pack(self.teacher, "q8")
        for bad in (b"", buf[:-1], buf + b"0", b"x" + buf[1:], buf[:4] + b"\x03" + buf[5:]):
            with self.assertRaises(ValueError):
                unpack(bad)

    def test_forward_selection_vs_explicit_lstsq(self):
        rng = np.random.default_rng(970)
        a, y = rng.normal(size=(64, 18)), rng.normal(size=64)
        order = candidate_order(a, y, 7, "greedy", 0)
        seq = []
        for i in range(7):
            def loss(j):
                sub = a[:, seq + [j]]
                return np.linalg.norm(sub @ np.linalg.lstsq(sub, y, rcond=None)[0] - y)
            seq.append(min(set(range(18)) - set(seq), key=loss))
        self.assertEqual(seq, order)

    def test_quantisation_bound(self):
        b = self.teacher.basis
        dec = unpack(pack(self.teacher, "q8")).basis
        half = np.max(abs(b), axis=1) / 254.
        self.assertTrue(np.all(np.abs(dec - b) <= half[:, None] + 1e-6))

    def test_transfer_inputs(self):
        x, y = training()
        self.assertEqual(x.shape, (3823, 64))
        self.assertEqual(set(y), {0, 1})
        self.assertTrue((x >= 0).all() and (x <= 16).all())

    def test_demo(self):
        obj = json.loads((ROOT / "results/demo.json").read_text())
        score = unpack(bytes(obj["octets"]))
        self.assertEqual(len(score.basis), 49)
        examples = obj["examples"]
        margin = score.margin([v["pixels"] for v in examples])
        assert_allclose(margin, [v["margin"] for v in examples], atol=2e-5)
        self.assertEqual(set(v["digit"] for v in examples), set(range(10)))

