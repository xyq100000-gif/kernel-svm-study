"""Small synthetic checks for training and deployment-width accounting."""

import unittest

import numpy as np
from scipy.special import logsumexp

from parity import codec
from parity.neural import L2, _gradients, fit_variants, hidden_width


def storage(d, h, o, bits):
    """Sum actual tensor byte counts including a bias and any scales."""
    weight = np.int8 if bits == 8 else np.float32
    shapes = ((h, d), (o, h))
    size = 16
    for shape in shapes:
        size += np.empty(shape, dtype=weight).nbytes
        size += np.empty(shape[0], dtype=np.float32).nbytes
        if bits == 8:
            size += np.empty(shape[0], dtype=np.float32).nbytes
    return size


def objective(x, y, params):
    w, b, v, c = params
    z = np.maximum(x @ w + b, 0) @ v + c
    if len(c) == 1:
        loss = np.logaddexp(0, z) - y * z
    else:
        loss = logsumexp(z, axis=1) - (y * z).sum(axis=1)
    return loss.mean() + L2 * ((w * w).sum() + (v * v).sum()) / 2


class TestNeural(unittest.TestCase):
    def test_budget_and_next_hidden_unit(self):
        widths = {
            (64, 1024): (3, 13, 11),
            (64, 2048): (7, 27, 23),
            (64, 4096): (15, 55, 48),
            (16, 1024): (13, 40, 27),
            (16, 2048): (28, 80, 57),
            (16, 4096): (56, 162, 117),
        }
        for (d, budget), expected in widths.items():
            for (o, bits), h in zip(((1, 32), (1, 8), (10, 8)), expected, strict=True):
                self.assertEqual(hidden_width(d, o, bits, budget), h)
                self.assertLessEqual(storage(d, h, o, bits), budget)
                self.assertGreater(storage(d, h + 1, o, bits), budget)
                self.assertEqual(hidden_width(d, o, bits, storage(d, h, o, bits)), h)

    def test_gradients_against_finite_differences(self):
        rng = np.random.default_rng(7)
        x = rng.random((7, 3))
        digits = np.arange(len(x))
        w = np.array([[1.0, -0.5], [-0.7, 0.3], [0.3, 0.8]])
        b = np.array([-0.3, -0.2])
        self.assertGreater(np.min(np.abs(x @ w + b)), 1e-4)
        self.assertTrue(np.any(x @ w + b < 0))
        self.assertTrue(np.any(x @ w + b > 0))
        for outputs in (1, 10):
            y = (digits % 2)[:, None] if outputs == 1 else np.eye(10)[digits]
            p = (w.copy(), b.copy(), rng.normal(size=(2, outputs)), rng.normal(size=outputs))
            grad = _gradients(x, y, p)
            step = 1e-6
            for tensor, expected in zip(p, grad, strict=True):
                numerical = np.empty_like(tensor)
                for idx in np.ndindex(tensor.shape):
                    old = tensor[idx]
                    tensor[idx] = old + step
                    hi = objective(x, y, p)
                    tensor[idx] = old - step
                    lo = objective(x, y, p)
                    tensor[idx] = old
                    numerical[idx] = (hi - lo) / (2 * step)
                np.testing.assert_allclose(expected, numerical, atol=2e-8, rtol=1e-6)

    def test_export_reproducibility_and_separate_copies(self):
        digits = np.tile(np.arange(10), 5)
        x = np.eye(16, dtype=np.float32)[digits]
        source = x.copy()
        models = fit_variants(x, digits, 1024)
        repeat = fit_variants(x, digits, 1024, seed=221)
        np.testing.assert_array_equal(x, source)
        expected = {
            "mlp32": (13, 1, 32),
            "mlp8same": (13, 1, 8),
            "mlp8": (40, 1, 8),
            "digit8": (27, 10, 8),
        }
        self.assertEqual(set(models), set(expected))
        for name, (h, o, bits) in expected.items():
            w, b, v, c, depth = models[name]
            self.assertEqual(depth, bits)
            self.assertEqual(
                (w.shape, b.shape, v.shape, c.shape), ((h, 16), (h,), (o, h), (o,))
            )
            self.assertLessEqual(storage(16, h, o, bits), 1024)
            blob = codec.neural(*models[name])
            self.assertEqual(len(blob), storage(16, h, o, bits))
            raw = (x * 100).astype(np.int64)
            np.testing.assert_array_equal(codec.score(blob, raw) >= 0, digits % 2)
            for param, check in zip(models[name][:-1], repeat[name][:-1], strict=True):
                self.assertEqual(param.dtype, np.float64)
                self.assertTrue(np.isfinite(param).all())
                np.testing.assert_array_equal(param, check)
            scores = np.maximum(x @ w.T + b, 0) @ v.T + c
            if o == 10:
                scores = logsumexp(scores[:, 1::2], axis=1) - logsumexp(
                    scores[:, ::2], axis=1
                )
            np.testing.assert_array_equal(scores.ravel() >= 0, digits % 2)
        for original, other in zip(
            models["mlp32"][:-1], models["mlp8same"][:-1], strict=True
        ):
            np.testing.assert_array_equal(original, other)
            self.assertFalse(np.shares_memory(original, other))

    def test_zero_and_underflowing_channel_scales(self):
        # The third row lies exactly on the smallest normal float32 scale.
        tiny = float(np.finfo(np.float32).tiny)
        w = np.zeros((3, 16))
        w[:, 0] = (0, 1e-46, 127 * tiny)
        blob = codec.neural(w, np.ones(3), np.ones((1, 3)), np.zeros(1), 8)
        scales = np.frombuffer(blob, dtype="<f4", count=3, offset=16 + w.size)
        np.testing.assert_array_equal(scales, [1.0, 1.0, tiny])
        weights, bias = codec.decode(blob).params[0]
        np.testing.assert_array_equal(weights[:2], np.zeros((2, 16)))
        self.assertEqual(weights[2, 0], w[2, 0])
        np.testing.assert_array_equal(bias, np.ones(3))

    def test_binary_fits_use_only_parity(self):
        digits = np.arange(10)
        x = np.eye(16)[digits]
        a = fit_variants(x, digits, 1024)
        b = fit_variants(x, (digits + 2) % 10, 1024)
        for key in ("mlp32", "mlp8same", "mlp8"):
            for left, right in zip(a[key][:-1], b[key][:-1], strict=True):
                np.testing.assert_array_equal(left, right)
        self.assertFalse(np.array_equal(a["digit8"][2], b["digit8"][2]))

    def test_reject_invalid_inputs(self):
        x = np.ones((3, 16))
        digits = np.array([0, 1, 9])
        for bad in (x[:0], x[:, 0], x * 1.1, -x, x * np.nan):
            with self.assertRaises(ValueError):
                fit_variants(bad, digits, 1024)
        for bad in (
            digits[:, None],
            digits[:-1],
            [-1, 0, 9],
            [0, 1, 10],
            [0, 2.1, 9],
            [0, np.nan, 1],
        ):
            with self.assertRaises(ValueError):
                fit_variants(x, bad, 1024)
        for bad in (-1, 0, 16, True, 1024.5):
            with self.assertRaises(ValueError):
                fit_variants(x, digits, bad)
        with self.assertRaises(ValueError):
            fit_variants(x, digits, 1024, seed=-1)
        with self.assertRaises(ValueError):
            hidden_width(16, 2, 8, 1024)
        with self.assertRaises(ValueError):
            hidden_width(16, 1, 16, 1024)


if __name__ == "__main__":
    unittest.main()
