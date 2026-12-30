"""Standalone assertion tests for module.noise.Noise (task P2-04)."""
import unittest

import numpy as np
from scipy.signal import welch

from module.noise import Noise


class TestNoiseModule(unittest.TestCase):
    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            Noise(-1.0, 1e-3, 0.0)
        with self.assertRaises(ValueError):
            Noise(float("nan"), 1e-3, 0.0)
        with self.assertRaises(ValueError):
            Noise(float("inf"), 1e-3, 0.0)
        with self.assertRaises(ValueError):
            Noise(1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            Noise(1.0, -1e-3, 0.0)
        with self.assertRaises(ValueError):
            Noise(1.0, float("inf"), 0.0)
        n = Noise(1.0, 1e-3, 0.0)
        with self.assertRaises(ValueError):
            n.fill_normal_chunk(-1)

    def test_one_sided_asd_properties(self):
        A = 1e-3
        dt = 1.0 / 128000.0
        n = Noise(A, dt, 0.0, seed=1)
        self.assertEqual(n.asd, A)
        self.assertEqual(n.one_sided_asd, A)
        self.assertEqual(n.asd_one_sided, A)
        self.assertEqual(n.psd_one_sided, A ** 2)
        self.assertEqual(n.psd_two_sided, A ** 2 / 2.0)
        self.assertEqual(n.variance, A ** 2 / (2.0 * dt))
        self.assertAlmostEqual(n.std, A / np.sqrt(2.0 * dt), places=15)

    def test_seed_reproducibility_and_streams(self):
        A, dt = 1e-3, 1.0 / 128000.0
        a = Noise.generate(1000, A, dt, 0.0, seed=7)
        b = Noise(A, dt, 0.0, seed=7)
        seq = np.array([b.next() for _ in range(1000)], dtype=np.float64)
        np.testing.assert_array_equal(a.ravel(), seq)

        s1 = Noise(A, dt, 0.0, seed=7).fill_normal_chunk(1000)
        s2 = Noise.generate(1000, A, dt, 0.0, seed=7)
        np.testing.assert_array_equal(s1, s2.ravel())

        r1 = Noise(A, dt, 0.0, seed=7)
        r2 = Noise(A, dt, 0.0, seed=7)
        np.testing.assert_array_equal(r1.fill_normal_chunk(100), r2.fill_normal_chunk(100))

    def test_sample_mean_and_variance(self):
        A = 1e-3
        dt = 1.0 / 128000.0
        N = 262144
        samples = Noise(A, dt, 0.0, seed=42).fill_normal_chunk(N)
        theory_var = A ** 2 / (2.0 * dt)
        theory_std = np.sqrt(theory_var)
        self.assertLess(abs(float(np.mean(samples))), 4.0 * theory_std / np.sqrt(N))
        self.assertLess(abs(float(np.var(samples)) / theory_var - 1.0), 0.01)

    def test_one_sided_asd_level(self):
        A = 1e-3
        fs = 128000.0
        dt = 1.0 / fs
        N = 2 ** 18
        samples = Noise(A, dt, 0.0, seed=42).fill_normal_chunk(N)
        freqs, pxx = welch(
            samples, fs=fs, window="hann", nperseg=4096, noverlap=2048,
            detrend=False, scaling="density",
        )
        asd = np.sqrt(pxx)
        band = (freqs >= 10e3) & (freqs <= 50e3)
        ratio = float(np.mean(asd[band]) / A)
        self.assertAlmostEqual(ratio, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
