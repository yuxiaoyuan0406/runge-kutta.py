"""P3 tests: Numba backend vs pure scalar reference (skipped if numba absent)."""
import json
import math
import os
import unittest

import numpy as np

import module

try:
    import numba  # noqa: F401
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

DT = 2.44140625e-7
FS = 128000.0


def make_config(steps=256, noise_asd=0.0, seed=9784, dt=DT, fs=FS):
    return {
        "runtime": steps * dt,
        "mechanic_dt": dt,
        "samp_rate": fs,
        "fs_pid": fs,
        "fs_sense": fs,
        "fs_feedback": fs,
        "mass": 2.5e-5,
        "spring_coef": 859.1382065499873,
        "damping_coef": 0.002526815470516618,
        "initial_state": [0.0, 0.0],
        "a1": 9.0,
        "a2": 28.0,
        "a3": 1.667,
        "pid_target": 0.0,
        "C0": 50.8e-12,
        "Cf": 11e-12,
        "gap": 1.545e-6,
        "v_ref": 4.0,
        "duty_cycle": 0.5,
        "extern_accel_amp": 9.80665,
        "extern_accel_freq": 125.0,
        "thermal_noise_asd": noise_asd,
        "thermal_noise_mean": 0.0,
        "noise_seed": seed,
        "readout_noise_asd": 0.0,
        "readout_noise_seed": 9785,
        "enable_feedback": True,
        "enable_pid": True,
    }


def normalized_max_diff(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = float(np.max(np.abs(af - bf)))
    scale = float(max(np.max(np.abs(af)), np.max(np.abs(bf))))
    return diff / scale if scale > 0 else diff


@unittest.skipUnless(_HAS_NUMBA, "numba not installed")
class TestNumbaBackend(unittest.TestCase):
    def _assert_equivalent(self, ref, got, tol, channels=None):
        channels = channels or (
            "x", "pid_cmd", "v_meas", "tick_index", "final_state",
            "v", "elec_force", "feedback_accel", "thermal_noise", "enabled",
        )
        for name in channels:
            a = getattr(ref, name)
            b = getattr(got, name)
            if a is None and b is None:
                continue
            self.assertIsNotNone(a, name)
            self.assertIsNotNone(b, name)
            self.assertEqual(a.shape, b.shape, name)
            if a.dtype == np.bool_:
                np.testing.assert_array_equal(a, b, err_msg=name)
            elif np.issubdtype(a.dtype, np.integer):
                np.testing.assert_array_equal(a, b, err_msg=name)
            else:
                diff = normalized_max_diff(a, b)
                self.assertLessEqual(diff, tol, f"{name}: normalized diff {diff}")
        self.assertEqual(ref.metadata["backend"], "python-scalar")
        self.assertEqual(got.metadata["backend"], "numba")
        self.assertEqual(got.metadata["R_pid"], ref.metadata["R_pid"])
        self.assertEqual(got.metadata["n_ticks"], ref.metadata["n_ticks"])

    def test_deterministic_scalar_vs_numba(self):
        cfg = make_config(256)
        ref = module.run_scalar(cfg, diagnostics=True)
        got = module.run_numba(cfg, diagnostics=True)
        self._assert_equivalent(ref, got, 1e-12)
        self.assertEqual(got.metadata["noise_source"], "none")

    def test_same_explicit_noise_samples_scalar_vs_numba(self):
        cfg = make_config(512, noise_asd=9.80665e-6, seed=2024)
        n_total = int(round(cfg["runtime"] / cfg["mechanic_dt"]))
        noise = module.Noise(
            cfg["thermal_noise_asd"], cfg["mechanic_dt"], 0.0, seed=cfg["noise_seed"]
        )
        samples = noise.fill_normal_chunk(n_total)
        ref = module.run_scalar(cfg, thermal_noise_samples=samples, diagnostics=True)
        got = module.run_numba(cfg, thermal_noise_samples=samples, diagnostics=True)
        self._assert_equivalent(ref, got, 1e-10)
        self.assertEqual(got.metadata["noise_block"], "explicit_samples")
        np.testing.assert_array_equal(got.thermal_noise, samples)

    def test_streaming_noise_scalar_vs_numba(self):
        cfg = make_config(512, noise_asd=1e-5, seed=777)
        ref = module.run_scalar(cfg, diagnostics=True)
        got = module.run_numba(cfg, diagnostics=True)
        self._assert_equivalent(ref, got, 1e-10)
        self.assertEqual(got.metadata["noise_block"], "pcg64_chunk")

    def test_fill_normal_chunk_matches_next_stream(self):
        a = module.Noise(9.80665e-6, DT, 0.0, seed=9784)
        b = module.Noise(9.80665e-6, DT, 0.0, seed=9784)
        chunk = a.fill_normal_chunk(1000)
        seq = np.array([b.next() for _ in range(1000)], dtype=np.float64)
        np.testing.assert_array_equal(chunk, seq)
        # Interleaving next() and fill_normal_chunk keeps the same stream.
        c = module.Noise(1e-5, DT, 0.0, seed=42)
        d = module.Noise(1e-5, DT, 0.0, seed=42)
        x1 = c.next()
        y1 = d.next()
        self.assertEqual(x1, y1)
        np.testing.assert_array_equal(c.fill_normal_chunk(10), d.fill_normal_chunk(10))

    def test_diagnostics_switch_numba(self):
        cfg = make_config(256, noise_asd=1e-5, seed=9)
        n_total = 256
        noise = module.Noise(cfg["thermal_noise_asd"], DT, 0.0, seed=9)
        samples = noise.fill_normal_chunk(n_total)
        off = module.run_numba(cfg, thermal_noise_samples=samples, diagnostics=False)
        on = module.run_numba(cfg, thermal_noise_samples=samples, diagnostics=True)
        self.assertIsNone(off.v)
        self.assertIsNotNone(on.v)
        np.testing.assert_array_equal(off.x, on.x)
        np.testing.assert_array_equal(off.pid_cmd, on.pid_cmd)
        np.testing.assert_array_equal(off.v_meas, on.v_meas)

    def test_128mhz_functional_schedule_numba(self):
        dt = 1.0 / 128e6
        cfg = make_config(steps=1000, dt=dt, fs=128000.0)
        ref = module.run_scalar(cfg, diagnostics=True)
        got = module.run_numba(cfg, diagnostics=True)
        self._assert_equivalent(ref, got, 1e-12)
        self.assertEqual(got.metadata["R_pid"], 1000)
        self.assertEqual(got.metadata["N_on"], 500)
        self.assertEqual(got.tick_index.tolist(), [0])
        self.assertEqual(bool(got.enabled[:500].any()), False)
        self.assertTrue(bool(got.enabled[500:].all()))

    def test_open_loop_numba_matches_scalar(self):
        cfg = make_config(128)
        cfg["enable_feedback"] = False
        cfg["enable_pid"] = False
        ref = module.run_scalar(cfg, diagnostics=True)
        got = module.run_numba(cfg, diagnostics=True)
        self._assert_equivalent(ref, got, 1e-12)
        self.assertEqual(got.pid_cmd.shape, (0,))

    def test_custom_callable_rejected_clearly(self):
        cfg = make_config(64)
        with self.assertRaises(NotImplementedError):
            module.run_numba(cfg, extern_accel=lambda t: math.sin(t))

    def test_invalid_config_rejected(self):
        cfg = make_config(64)
        del cfg["a1"]
        with self.assertRaises(KeyError):
            module.run_numba(cfg)


if __name__ == "__main__":
    unittest.main()
