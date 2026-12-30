"""Plant analytic-solution / energy / zero-input tests (task P2-04)."""
import math
import unittest

from module.plant import rk4_step

DT = 2.44140625e-7  # 1 / 4.096 MHz
M = 2.5e-5
K = 859.1382065499873
B = 0.002526815470516618


class TestPlantAnalytic(unittest.TestCase):
    def test_underdamped_free_decay_matches_analytic(self):
        x0, v0 = 1e-9, 0.0
        wn = math.sqrt(K / M)
        zeta = B / (2.0 * math.sqrt(K * M))
        wd = wn * math.sqrt(1.0 - zeta ** 2)

        def exact(t):
            decay = math.exp(-zeta * wn * t)
            return decay * (
                x0 * math.cos(wd * t)
                + (v0 + zeta * wn * x0) / wd * math.sin(wd * t)
            )

        x, v = x0, v0
        max_err = 0.0
        for n in range(4000):
            x, v = rk4_step(
                x, v, n * DT, DT, M, K, B, lambda t, xx: 0.0, 0.0
            )
            err = abs(x - exact((n + 1) * DT))
            if err > max_err:
                max_err = err
        self.assertLess(max_err / abs(x0), 1e-8)

    def test_undamped_energy_conserved(self):
        b0 = 0.0
        x, v = 1e-9, 0.0
        energy0 = 0.5 * K * x * x + 0.5 * M * v * v
        for n in range(4000):
            x, v = rk4_step(
                x, v, n * DT, DT, M, K, b0, lambda t, xx: 0.0, 0.0
            )
        energy = 0.5 * K * x * x + 0.5 * M * v * v
        self.assertLess(abs(energy - energy0) / energy0, 1e-8)

    def test_zero_input_zero_state(self):
        x, v = rk4_step(0.0, 0.0, 0.0, DT, M, K, B, lambda t, xx: 0.0, 0.0)
        self.assertEqual(x, 0.0)
        self.assertEqual(v, 0.0)


if __name__ == "__main__":
    unittest.main()
