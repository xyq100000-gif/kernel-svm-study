from unittest import TestCase
import numpy as np

from parity.data import folds, load, images, counts, shifts
from parity import train, metrics, evaluate


class Protocol(TestCase):
    def test_folds(self):
        for task in train.TASKS:
            t = load(task, "train")
            self.assertEqual(len(np.unique(t.raw, axis=0)), len(t.raw))
            ids = list(folds(t))
            self.assertEqual(len(ids), 3)
            self.assertEqual(sorted(i for _, val in ids for i in val), list(range(len(t.raw))))
            if t.groups is not None:
                for a, b in ids:
                    self.assertEqual(len(set(t.groups[a])), 20)
                    self.assertEqual(len(set(t.groups[b])), 10)
                    self.assertFalse(set(t.groups[a]) & set(t.groups[b]))

    def test_original_ink_and_shifts(self):
        ref = images("train")
        np.testing.assert_array_equal(counts(ref), load("optical", "train").raw)
        x = np.zeros((1, 32, 32), np.uint8)
        x[0, 0, 0] = 1
        x[0, 3, 3] = 1
        moved = dict(shifts(x))
        self.assertEqual(moved["left"][0].sum(), 1)
        self.assertEqual(moved["up"][0].sum(), 1)
        self.assertEqual(moved["right"][0, 1], 1)
        self.assertEqual(moved["down"][0, 8], 1)

    def test_model_selection(self):
        mock = [
            dict(method=n, budget=b, ba=f, bytes=s)
            for b in train.BUDGETS
            for n, f, s in [
                ("C", 0.98, 800),
                ("B", 0.99, 998),
                ("A", 0.99, 998),
                ("D", 0.986, 900),
            ]
        ]
        d = train.decide(mock)
        self.assertEqual(d["at_budget"]["1024"], "A")
        self.assertEqual(d["smallest_near_best"]["method"], "D")
        self.assertEqual(d["smallest_near_best"]["budget"], 1024)

    def test_bootstrap_swap(self):
        rng = np.random.default_rng(17)
        g = np.repeat(np.arange(14), 32)
        y = np.tile([0, 1], len(g) // 2)
        a, b = (rng.integers(2, size=len(y)) for _ in range(2))
        p = evaluate.cluster_contrast(y, g, a, b)
        q = evaluate.cluster_contrast(y, g, b, a)
        self.assertAlmostEqual(p["bootstrap_low"], -q["bootstrap_high"])
        self.assertAlmostEqual(p["difference"], (a == y).mean() - (b == y).mean())
        self.assertEqual(p["wins"], q["losses"])
        self.assertEqual(sum(evaluate.agreement(y, a, b).values()), len(y))

    def test_ties(self):
        y = np.array([0, 1])
        m = np.zeros(2)
        acc = metrics.metrics(y, m)
        self.assertEqual(acc["tn"], 1)
        self.assertEqual(acc["fn"], 1)
        decision = evaluate.review(4092, y, m, train.threshold(m))
        self.assertIsNone(decision["error_if_retained"])
        self.assertEqual(decision["reviewed"], 2)
        self.assertEqual(decision["threshold_bytes"], 4100)

    def test_duplicate_file_and_size_contracts(self):
        from parity.metrics import pack, unpack
        from parity.codec import linear

        v = pack("pen", 1024, "linear", 221, linear(np.arange(16), 0.0))
        for key in ("bytes", "bits", "width", "outputs"):
            modified = dict(v)
            modified[key] += 1
            with self.assertRaises(ValueError):
                unpack(modified)
