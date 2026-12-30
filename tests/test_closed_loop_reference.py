"""Automated tests for the P1 frozen reference closed loop (V1.3)."""
import json
import math
import os
import unittest

import numpy as np
import simpy

import module
from module.actuator import electrostatic_force, feedback_enabled, enabled_steps
from module.controller import PIDController
from module.plant import rk4_step
from module.sensor import c2v_voltage, ReadoutChain, PassThroughADC

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DT = 2.44140625e-7  # 1 / 4.096 MHz
FS = 128000.0


def make_config(steps=64, noise_asd=0.0, seed=9784, dt=DT, fs=FS):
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
    }


class TestPIDReduced(unittest.TestCase):
    def test_golden_ticks(self):
        a1, a2, a3 = 9.0, 28.0, 1.667
        ctrl = PIDController(a1, a2, a3)
        e_prev, i_state = 0.0, 0.0
        for measurement in (1e-3, 2e-3, 1.5e-3, 0.0, -1e-3):
            e = measurement  # target 0, error = measurement
            diff = e - e_prev
            i_state = i_state + e_prev
            expected = a1 * e + a2 * diff + a3 * i_state
            got = ctrl.tick(measurement)
            self.assertAlmostEqual(got, expected, places=15)
            state = ctrl.get_state()
            self.assertEqual(state["e_prev"], e)
            self.assertEqual(state["i_state"], i_state)
            self.assertEqual(state["out"], expected)
            e_prev = e
        # Higher-order states / coefficients are gone.
        state = ctrl.get_state()
        for forbidden in ("inter1", "inter2", "a4", "a5", "b1", "b2"):
            self.assertNotIn(forbidden, state)

    def test_reset(self):
        ctrl = PIDController(9.0, 28.0, 1.667)
        ctrl.tick(1e-3)
        ctrl.reset()
        self.assertEqual(ctrl.get_state()["e_prev"], 0.0)
        self.assertEqual(ctrl.get_state()["i_state"], 0.0)
        self.assertEqual(ctrl.get_state()["out"], 0.0)
        self.assertEqual(ctrl.a1, 9.0)

    def test_nonzero_target(self):
        ctrl = PIDController(1.0, 0.0, 0.0, target=2.0)
        self.assertAlmostEqual(ctrl.tick(5.0), 3.0, places=15)


class TestActuator(unittest.TestCase):
    def test_real_plate_force_and_residual(self):
        C0, gap, v_ref = 50.8e-12, 1.545e-6, 4.0
        x = 0.2 * gap
        u_c = 1.5
        coef = 0.5 * C0 / gap
        u = x / gap
        expected_enabled = (
            coef * (v_ref - u_c) ** 2 / (1 - u) ** 2
            - coef * (u_c + v_ref) ** 2 / (1 + u) ** 2
        )
        self.assertAlmostEqual(
            electrostatic_force(x, u_c, True, C0, gap, v_ref), expected_enabled, places=18
        )
        # Disabled: u_c = 0, residual v_ref force remains for x != 0.
        residual = electrostatic_force(x, u_c, False, C0, gap, v_ref)
        expected_residual = (
            coef * v_ref ** 2 / (1 - u) ** 2 - coef * v_ref ** 2 / (1 + u) ** 2
        )
        self.assertAlmostEqual(residual, expected_residual, places=18)
        self.assertNotEqual(residual, 0.0)
        # At x = 0 the residual force vanishes by symmetry.
        self.assertEqual(electrostatic_force(0.0, u_c, False, C0, gap, v_ref), 0.0)
        # Sign: positive x makes the top gap smaller, so the net residual
        # force pulls towards +x (F_t > F_b); it is not a restoring force.
        self.assertGreater(residual, 0.0)

    def test_duty_phase_standard(self):
        R, N_on = 32, enabled_steps(0.5, 32)
        self.assertEqual(N_on, 16)
        seq = [feedback_enabled(n, R, N_on) for n in range(64)]
        self.assertEqual(seq, [False] * 16 + [True] * 16 + [False] * 16 + [True] * 16)

    def test_duty_phase_128mhz(self):
        R, N_on = 1000, enabled_steps(0.5, 1000)
        self.assertEqual(N_on, 500)
        seq = [feedback_enabled(n, R, N_on) for n in range(1000)]
        self.assertEqual(seq, [False] * 500 + [True] * 500)

    def test_duty_boundary_points(self):
        checks = [
            (32, 16, {0: False, 15: False, 16: True, 31: True,
                      32: False, 47: False, 48: True, 63: True}),
            (1000, 500, {0: False, 499: False, 500: True, 999: True,
                         1000: False, 1499: False, 1500: True}),
        ]
        for R_fb, N_on, points in checks:
            for n, expected in points.items():
                self.assertEqual(
                    feedback_enabled(n, R_fb, N_on), expected,
                    f"R_fb={R_fb} N_on={N_on} n={n}",
                )


class TestSensor(unittest.TestCase):
    def test_zero_sign_symmetry_small_signal(self):
        C0, gap, Cf, v_ref = 50.8e-12, 1.545e-6, 11e-12, 4.0
        self.assertEqual(c2v_voltage(0.0, C0, gap, Cf, v_ref), 0.0)
        x = 1e-10
        vp = c2v_voltage(x, C0, gap, Cf, v_ref)
        vm = c2v_voltage(-x, C0, gap, Cf, v_ref)
        self.assertAlmostEqual(vp, -vm, places=15)
        sensitivity = 4 * v_ref * C0 / (Cf * gap)
        self.assertAlmostEqual(vp / x, sensitivity, delta=abs(sensitivity) * 1e-5)
        with self.assertRaises(ValueError):
            c2v_voltage(gap, C0, gap, Cf, v_ref)

    def test_readout_chain_baseline_and_optional(self):
        C0, gap, Cf, v_ref = 50.8e-12, 1.545e-6, 11e-12, 4.0
        x = 2e-10
        analog = c2v_voltage(x, C0, gap, Cf, v_ref)
        chain = ReadoutChain(C0, gap, Cf, v_ref)  # baseline: noise off, ADC pass-through
        self.assertIsInstance(chain.adc, PassThroughADC)
        self.assertEqual(chain.measure(x), analog)

        class ConstNoise:
            def next(self):
                return 1e-3

        class QuantADC:
            def quantize(self, v):
                return round(v, 4)

        noisy = ReadoutChain(C0, gap, Cf, v_ref, readout_noise=ConstNoise())
        self.assertAlmostEqual(noisy.measure(x), analog + 1e-3, places=15)
        quant = ReadoutChain(C0, gap, Cf, v_ref, readout_noise=ConstNoise(), adc=QuantADC())
        self.assertEqual(quant.measure(x), round(analog + 1e-3, 4))


class TestPlant(unittest.TestCase):
    def test_zero_input_zero_state(self):
        x, v = rk4_step(0.0, 0.0, 0.0, DT, 2.5e-5, 859.138, 0.0025, lambda t, x: 0.0, 0.0)
        self.assertEqual(x, 0.0)
        self.assertEqual(v, 0.0)

    def test_matches_independent_rk4(self):
        m, k, b = 2.5e-5, 859.1382065499873, 0.002526815470516618
        amp, freq = 9.80665, 125.0

        def forcing(t, x):
            return amp * math.sin(2 * math.pi * freq * t)

        x, v = 1e-9, 0.0
        for n in range(200):
            t = n * DT
            # Straight reconstruction of the RK4 stages with numpy scalars.
            stages = []
            for c in (0.0, 0.5, 0.5, 1.0):
                if c == 0.0:
                    xs, vs = x, v
                elif stages and c == 0.5 and len(stages) == 1:
                    xs, vs = x + stages[0][0] * DT / 2, v + stages[0][1] * DT / 2
                elif stages and c == 0.5:
                    xs, vs = x + stages[1][0] * DT / 2, v + stages[1][1] * DT / 2
                else:
                    xs, vs = x + stages[2][0] * DT, v + stages[2][1] * DT
                stages.append((vs, forcing(t + c * DT, xs) - (k * xs + b * vs) / m))
            dx = sum(w * s[0] for w, s in zip((1, 2, 2, 1), stages)) / 6
            dv = sum(w * s[1] for w, s in zip((1, 2, 2, 1), stages)) / 6
            x_new = x + DT * dx
            v_new = v + DT * dv
            x_ref, v_ref = rk4_step(x, v, t, DT, m, k, b, forcing, 0.0)
            self.assertAlmostEqual(x_ref, x_new, places=18)
            self.assertAlmostEqual(v_ref, v_new, places=18)
            x, v = x_ref, v_ref

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            rk4_step(float("nan"), 0.0, 0.0, DT, 2.5e-5, 1.0, 1.0, lambda t, x: 0.0)


class TestSystemReference(unittest.TestCase):
    def test_schedule_counts_and_outputs(self):
        env = simpy.Environment()
        system = module.System(env, make_config(64), diagnostics=True)
        env.run()
        res = system.result
        self.assertEqual(res.x.shape, (64,))
        self.assertEqual(res.pid_cmd.shape, (2,))
        self.assertEqual(res.v_meas.shape, (2,))
        self.assertEqual(res.tick_index.tolist(), [0, 32])
        self.assertEqual(res.final_state.shape, (2,))
        self.assertEqual(res.metadata["backend"], "python-simpy")
        self.assertEqual(res.metadata["R_pid"], 32)
        self.assertEqual(res.metadata["N_on"], 16)
        self.assertEqual(res.metadata["n_ticks_recorded"], 2)
        enabled = res.enabled.tolist()
        self.assertEqual(enabled, [False] * 16 + [True] * 16 + [False] * 16 + [True] * 16)
        self.assertEqual(res.v.shape, (64,))
        self.assertEqual(res.elec_force.shape, (64,))
        self.assertEqual(res.thermal_noise.shape, (64,))

    def test_pid_uses_c2v_snapshot(self):
        env = simpy.Environment()
        cfg = make_config(64)
        system = module.System(env, cfg)
        env.run()
        res = system.result
        x_snapshot_0 = res.x[0]
        x_snapshot_32 = res.x[32]
        v0 = c2v_voltage(x_snapshot_0, cfg["C0"], cfg["gap"], cfg["Cf"], cfg["v_ref"])
        v1 = c2v_voltage(x_snapshot_32, cfg["C0"], cfg["gap"], cfg["Cf"], cfg["v_ref"])
        self.assertEqual(res.v_meas[0], v0)
        self.assertEqual(res.v_meas[1], v1)
        self.assertEqual(res.pid_cmd[0], 9.0 * v0 + 28.0 * (v0 - 0.0) + 1.667 * 0.0)
        self.assertEqual(
            res.pid_cmd[1],
            9.0 * v1 + 28.0 * (v1 - v0) + 1.667 * (0.0 + v0),
        )

    def test_diagnostics_switch_does_not_change_trajectory_or_rng(self):
        cfg = make_config(128, noise_asd=1e-5, seed=12345)
        env_a = simpy.Environment()
        a = module.System(env_a, cfg, diagnostics=False)
        env_a.run()
        env_b = simpy.Environment()
        b = module.System(env_b, cfg, diagnostics=True)
        env_b.run()
        np.testing.assert_array_equal(a.result.x, b.result.x)
        self.assertIsNone(a.result.v)
        self.assertIsNotNone(b.result.v)
        self.assertTrue(np.any(b.result.thermal_noise != 0.0))
        np.testing.assert_array_equal(a.result.pid_cmd, b.result.pid_cmd)

    def test_xiong_config_constructs_and_runs(self):
        with open(os.path.join(REPO_ROOT, "parameters", "xiong-2018.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["runtime"] = 64 * cfg["mechanic_dt"]
        env = simpy.Environment()
        system = module.System(env, cfg)
        env.run()
        self.assertEqual(system.result.x.shape, (64,))
        self.assertEqual(system.result.tick_index.tolist(), [0, 32])

    def test_128mhz_functional_schedule(self):
        dt = 1.0 / 128e6
        cfg = make_config(steps=1000, dt=dt, fs=128000.0)
        env = simpy.Environment()
        system = module.System(env, cfg, diagnostics=True)
        env.run()
        res = system.result
        self.assertEqual(res.metadata["R_pid"], 1000)
        self.assertEqual(res.metadata["R_fb"], 1000)
        self.assertEqual(res.metadata["N_on"], 500)
        self.assertEqual(res.tick_index.tolist(), [0])
        self.assertEqual(res.enabled[:500].any(), False)
        self.assertTrue(res.enabled[500:].all())

    def test_invalid_configs_fail_loudly(self):
        with self.assertRaises(KeyError):
            module.System(simpy.Environment(), {k: v for k, v in make_config().items() if k != "a1"})
        bad = make_config()
        bad["runtime"] = 1.5 * DT
        with self.assertRaises(ValueError):
            module.System(simpy.Environment(), bad)
        bad = make_config()
        bad["initial_state"] = [float("nan"), 0.0]
        with self.assertRaises(ValueError):
            module.System(simpy.Environment(), bad)
        bad = make_config()
        bad["thermal_noise_asd"] = -1.0
        with self.assertRaises(ValueError):
            module.System(simpy.Environment(), bad)


class TestP2ScalarReference(unittest.TestCase):
    """P2: pure scalar runner vs SimPy reference and contract checks."""

    def _run_simpy(self, cfg, **kwargs):
        env = simpy.Environment()
        system = module.System(env, cfg, **kwargs)
        env.run()
        return system.result

    def test_scalar_matches_simpy_deterministic(self):
        cfg = make_config(256, noise_asd=0.0)
        ref = self._run_simpy(cfg, diagnostics=True)
        got = module.run_scalar(cfg, diagnostics=True)
        self.assertEqual(ref.metadata["backend"], "python-simpy")
        self.assertEqual(got.metadata["backend"], "python-scalar")
        self.assertEqual(ref.x.shape, got.x.shape)
        self.assertEqual(ref.pid_cmd.shape, got.pid_cmd.shape)
        self.assertEqual(ref.tick_index.shape, got.tick_index.shape)
        np.testing.assert_array_equal(ref.x, got.x)
        np.testing.assert_array_equal(ref.pid_cmd, got.pid_cmd)
        np.testing.assert_array_equal(ref.v_meas, got.v_meas)
        np.testing.assert_array_equal(ref.tick_index, got.tick_index)
        np.testing.assert_array_equal(ref.final_state, got.final_state)
        np.testing.assert_array_equal(ref.v, got.v)
        np.testing.assert_array_equal(ref.elec_force, got.elec_force)
        np.testing.assert_array_equal(ref.enabled, got.enabled)
        self.assertTrue(ref.metadata["noise_source"] == "none")

    def test_scalar_matches_simpy_same_explicit_noise_samples(self):
        cfg = make_config(256, noise_asd=9.80665e-6, seed=777)
        noise = module.Noise(
            cfg["thermal_noise_asd"], cfg["mechanic_dt"], 0.0, seed=cfg["noise_seed"]
        )
        samples = np.array([noise.next() for _ in range(256)], dtype=np.float64)
        self.assertTrue(np.any(samples != 0.0))
        ref = self._run_simpy(cfg, thermal_noise_samples=samples, diagnostics=True)
        got = module.run_scalar(cfg, thermal_noise_samples=samples, diagnostics=True)
        self.assertEqual(ref.metadata["noise_source"], "explicit_samples")
        self.assertEqual(got.metadata["noise_source"], "explicit_samples")
        np.testing.assert_array_equal(ref.x, got.x)
        np.testing.assert_array_equal(ref.v, got.v)
        np.testing.assert_array_equal(ref.pid_cmd, got.pid_cmd)
        np.testing.assert_array_equal(ref.thermal_noise, samples)
        np.testing.assert_array_equal(ref.tick_index, got.tick_index)
        np.testing.assert_array_equal(ref.enabled, got.enabled)

    def test_scalar_matches_simpy_streaming_noise(self):
        cfg = make_config(512, noise_asd=1e-5, seed=321)
        ref = self._run_simpy(cfg, diagnostics=True)
        got = module.run_scalar(cfg, diagnostics=True)
        np.testing.assert_array_equal(ref.x, got.x)
        np.testing.assert_array_equal(ref.pid_cmd, got.pid_cmd)
        np.testing.assert_array_equal(ref.thermal_noise, got.thermal_noise)
        self.assertTrue(np.any(ref.thermal_noise != 0.0))

    def test_global_diagnostics_switch_only_records(self):
        old = module.get_diag_save()
        cfg = make_config(128, noise_asd=1e-5, seed=55)
        try:
            module.set_diag_save(False)
            self.assertFalse(module.get_diag_save())
            off = module.run_scalar(cfg)
            self.assertIsNone(off.v)
            module.set_diag_save(True)
            self.assertTrue(module.get_diag_save())
            on = module.run_scalar(cfg)
            self.assertIsNotNone(on.v)
            self.assertIsNotNone(on.thermal_noise)
            np.testing.assert_array_equal(off.x, on.x)
            np.testing.assert_array_equal(off.pid_cmd, on.pid_cmd)
            np.testing.assert_array_equal(off.v_meas, on.v_meas)
        finally:
            module.set_diag_save(old)

    def test_open_loop_flags(self):
        cfg = make_config(64)
        cfg["enable_feedback"] = False
        cfg["enable_pid"] = False
        res = module.run_scalar(cfg, diagnostics=True)
        self.assertEqual(res.pid_cmd.shape, (0,))
        self.assertEqual(res.v_meas.shape, (0,))
        self.assertEqual(res.tick_index.shape, (0,))
        self.assertFalse(bool(res.enabled.any()))
        self.assertTrue(bool(np.all(res.elec_force == 0.0)))
        # Open loop must equal the bare plant RK4 with only the external sine.
        amp = cfg["extern_accel_amp"]
        freq = cfg["extern_accel_freq"]
        x, v = 0.0, 0.0
        for n in range(64):
            t = n * DT
            x, v = rk4_step(
                x, v, t, DT, cfg["mass"], cfg["spring_coef"], cfg["damping_coef"],
                lambda tt, xx: amp * math.sin(2 * math.pi * freq * tt), 0.0,
            )
        np.testing.assert_array_equal(res.final_state, np.array([x, v]))

    def test_invalid_noise_samples(self):
        cfg = make_config(64)
        with self.assertRaises(ValueError):
            module.run_scalar(cfg, thermal_noise_samples=np.zeros(10))
        with self.assertRaises(ValueError):
            module.run_scalar(cfg, thermal_noise_samples=np.full(64, np.nan))
        with self.assertRaises(ValueError):
            module.run_scalar(
                cfg,
                thermal_noise=module.Noise(1e-5, DT, 0.0, seed=1),
                thermal_noise_samples=np.zeros(64),
            )

    def test_preallocated_float64_outputs(self):
        cfg = make_config(64)
        res = module.run_scalar(cfg)
        self.assertIsInstance(res.x, np.ndarray)
        self.assertEqual(res.x.dtype, np.float64)
        self.assertEqual(res.x.shape, (64,))
        self.assertEqual(res.tick_index.dtype, np.int64)

    def test_open_loop_feedback_disabled_pid_enabled(self):
        cfg = make_config(64)
        cfg["enable_feedback"] = False
        res = module.run_scalar(cfg, diagnostics=True)
        self.assertEqual(res.tick_index.tolist(), [0, 32])
        self.assertTrue(bool(np.all(res.elec_force == 0.0)))
        self.assertFalse(bool(res.enabled.any()))
        self.assertEqual(res.pid_cmd[0], 0.0)       # x0=0 -> 0 V -> 0 cmd
        self.assertNotEqual(res.pid_cmd[1], 0.0)    # external sine moved x by n=32


class _ZeroController:
    """Dummy controller: always outputs 0, counts ticks."""

    def __init__(self):
        self.calls = 0

    def tick(self, measurement, target):
        self.calls += 1
        return 0.0

    def get_state(self):
        return {}


class _ConstController:
    """Dummy controller: always outputs 1.0."""

    def tick(self, measurement, target):
        return 1.0

    def get_state(self):
        return {}


class _ConstQuantizer:
    """Dummy command mapper: maps any controller output to 0.5."""

    def map(self, command):
        return 0.5


class TestPluginInterfaces(unittest.TestCase):
    """P3 follow-up: controller / command-quantizer plugin boundaries (4b)."""

    def test_custom_controller_replaces_pid_without_scheduler_change(self):
        cfg = make_config(64)
        ctrl = _ZeroController()
        res = module.run_scalar(cfg, controller=ctrl, diagnostics=True)
        self.assertEqual(ctrl.calls, 2)
        self.assertEqual(res.tick_index.tolist(), [0, 32])
        self.assertEqual(res.pid_cmd.shape, (2,))
        self.assertTrue(bool(np.all(res.pid_cmd == 0.0)))
        # C2V measurement chain still runs at every tick.
        self.assertEqual(res.v_meas.shape, (2,))
        self.assertEqual(res.metadata["controller"], "_ZeroController")
        self.assertTrue(res.metadata["custom_controller"])
        self.assertEqual(res.metadata["command_quantizer"], "identity")

    def test_custom_command_quantizer_maps_actuator_command_not_recorded_pid(self):
        cfg = make_config(64)
        res = module.run_scalar(
            cfg, controller=_ConstController(), command_quantizer=_ConstQuantizer(),
            diagnostics=True,
        )
        # Recorded pid_cmd is the raw controller output (1.0); the actuator
        # receives the mapped physical command (0.5) from step 1 onward.
        self.assertTrue(bool(np.all(res.pid_cmd == 1.0)))
        self.assertEqual(res.metadata["command_quantizer"], "_ConstQuantizer")
        self.assertTrue(res.metadata["custom_command_quantizer"])
        expected_force = electrostatic_force(
            float(res.x[16]), 0.5, True,
            cfg["C0"], cfg["gap"], cfg["v_ref"],
        )
        other_force = electrostatic_force(
            float(res.x[16]), 1.0, True,
            cfg["C0"], cfg["gap"], cfg["v_ref"],
        )
        self.assertAlmostEqual(float(res.elec_force[16]), expected_force, places=18)
        self.assertNotEqual(expected_force, other_force)

    def test_identity_quantizer_is_numerically_identical_to_baseline(self):
        cfg = make_config(128, noise_asd=1e-5, seed=123)
        base = module.run_scalar(cfg, diagnostics=True)
        ident = module.run_scalar(cfg, diagnostics=True, command_quantizer=lambda v: v)
        np.testing.assert_array_equal(base.x, ident.x)
        np.testing.assert_array_equal(base.pid_cmd, ident.pid_cmd)
        np.testing.assert_array_equal(base.v_meas, ident.v_meas)

    def test_custom_controller_and_quantizer_on_simpy_adapter(self):
        env = simpy.Environment()
        system = module.System(
            env, make_config(64), controller=_ConstController(),
            command_quantizer=_ConstQuantizer(),
        )
        env.run()
        self.assertTrue(bool(np.all(system.result.pid_cmd == 1.0)))
        self.assertEqual(system.result.metadata["controller"], "_ConstController")

    def test_numba_rejects_custom_controller_or_quantizer(self):
        cfg = make_config(64)
        with self.assertRaises(NotImplementedError):
            module.run_numba(cfg, controller=_ConstController())
        with self.assertRaises(NotImplementedError):
            module.run_numba(cfg, command_quantizer=lambda v: v)

    def test_invalid_plugin_objects_rejected(self):
        cfg = make_config(64)
        with self.assertRaises(TypeError):
            module.run_scalar(cfg, controller=object())
        with self.assertRaises(TypeError):
            module.run_scalar(cfg, command_quantizer=object())


if __name__ == "__main__":
    unittest.main()
