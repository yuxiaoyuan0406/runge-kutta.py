"""Closed-loop MEMS accelerometer reference model (Python + SimPy).

This is the P1 reference closed loop frozen by the V1.3 task book:

* scheme A continuous-output P/I/D reduced controller (``a1/a2/a3`` only);
* C2V actually in the loop, with optional readout-noise / ADC adapters at the
  C2V output end (baseline: readout noise off, ADC pass-through);
* real top/bottom plate electrostatic force with duty gating, *second half*
  of each feedback period enabled;
* explicit integer-step causal order for every mechanical micro-step::

      Mechanical (step n, uses enabled(n) and held pid_cmd)
        -> Controller (if n % R_sense == 0 sample snapshot; if n % R_pid == 0
           tick PID; new pid_cmd effective from step n+1)
        -> Feedback phase (enabled(n+1) computed for the next step)

No ``1 ns / 2 ns`` sub-grid delays are used.  Time is ``t = n * dt_mech`` with
integer ``n``; the PID / duty phase are computed from integer counters.

Default result channels (frozen section 5.6):
    * ``x``: every mechanical micro-step (N points, float64);
    * ``pid_cmd``, ``v_meas``, ``tick_index``: every PID update (128 kHz);
    * ``metadata``: config snapshot, seed, backend, counts, timing, RSS.

Additional diagnostics (``v``, per-step electrostatic force / feedback
acceleration, thermal noise sample, enabled phase) are only recorded when
``diagnostics=True``; the switch never changes the trajectory, scheduling or
RNG consumption.

The legacy ``SystemState`` / ``SpringDampingSystem`` / ``module.PID`` /
``ElecFeedback`` classes are kept for old SimPy comparison runs; they are not
used by this reference implementation.
"""
from dataclasses import dataclass, field
from math import isfinite, sin, pi
import copy
import platform
import resource
import time
from typing import Optional

import numpy as np
import simpy

from .actuator import electrostatic_force, feedback_enabled, enabled_steps
from .controller import PIDController
from .noise import Noise
from .plant import rk4_step, validate_plant_params
from .sensor import ReadoutChain


@dataclass
class SystemState:
    """Legacy shared state kept only for old modules / old SimPy examples."""
    mass_block_state: np.ndarray = field(default_factory=lambda: np.array([0, 0], np.float64))
    pid_cmd: float = 0
    elec_feedback_enable: bool = True

    def get_displacement(self) -> float:
        return self.mass_block_state[0]


def external_force(t: float):
    """Legacy default forcing used by the old ``module.System``."""
    return 0.00004 * np.sin(2 * np.pi * 5e1 * t)


@dataclass
class SystemResult:
    """Result object returned by the reference closed loop."""
    x: np.ndarray
    pid_cmd: np.ndarray
    v_meas: np.ndarray
    tick_index: np.ndarray
    final_state: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)
    v: Optional[np.ndarray] = None
    elec_force: Optional[np.ndarray] = None
    feedback_accel: Optional[np.ndarray] = None
    thermal_noise: Optional[np.ndarray] = None
    enabled: Optional[np.ndarray] = None


_REQUIRED_CONFIG_KEYS = (
    "runtime", "mechanic_dt", "samp_rate", "mass", "spring_coef",
    "damping_coef", "a1", "a2", "a3", "C0", "Cf", "gap", "v_ref",
)

_BENCHMARK_EXTRA_DEFAULTS = {
    "initial_state": [0.0, 0.0],
    "pid_target": 0.0,
    "duty_cycle": 0.5,
    "extern_accel_amp": 9.80665,   # 1 g peak
    "extern_accel_freq": 125.0,    # Hz
    "thermal_noise_asd": 0.0,      # one-sided ASD, baseline benchmark overrides
    "thermal_noise_mean": 0.0,
    "noise_seed": 9784,
    "readout_noise_asd": 0.0,      # baseline disabled
    "readout_noise_seed": 9785,
}


def _integer_ratio(fs_mech: float, fs: float, name: str) -> int:
    if not isinstance(fs, (int, float)) or not isfinite(fs) or fs <= 0:
        raise ValueError(f"{name} must be a finite positive frequency, got {fs!r}")
    ratio = fs_mech / fs
    n = int(round(ratio))
    if n < 1 or abs(ratio - n) > 1e-9 * max(1.0, abs(ratio)):
        raise ValueError(
            f"{name}={fs!r} is not an integer divider of fs_mech={fs_mech!r} "
            f"(ratio={ratio!r})"
        )
    return n


class System:
    """Frozen V1.3 Python/SimPy reference closed loop.

    ``System(env, config, ...)`` validates the explicit parameter contract and
    registers a SimPy process ``run()``.  Calling ``env.run()`` executes the
    whole simulation; results are in ``self.result`` after completion.
    """

    def __init__(
        self,
        env: simpy.Environment,
        config: dict,
        extern_accel=None,
        thermal_noise=None,
        diagnostics: bool = False,
        adc=None,
        readout_noise=None,
    ) -> None:
        self.env = env
        self.config = copy.deepcopy(dict(config))
        cfg = dict(self.config)

        missing = [key for key in _REQUIRED_CONFIG_KEYS if key not in cfg]
        if missing:
            raise KeyError(
                "closed-loop config is missing required keys: " + ", ".join(missing)
            )
        for key, default in _BENCHMARK_EXTRA_DEFAULTS.items():
            cfg.setdefault(key, default)

        self.diagnostics = bool(diagnostics)

        self.mass = float(cfg["mass"])
        self.spring_coef = float(cfg["spring_coef"])
        self.damping_coef = float(cfg["damping_coef"])
        self.dt = float(cfg["mechanic_dt"])
        validate_plant_params(self.mass, self.spring_coef, self.damping_coef, self.dt)

        self.fs_mech = 1.0 / self.dt
        fs_pid = float(cfg.get("fs_pid", cfg["samp_rate"]))
        fs_sense = float(cfg.get("fs_sense", fs_pid))
        fs_feedback = float(cfg.get("fs_feedback", fs_pid))
        self.fs_pid = fs_pid
        self.fs_sense = fs_sense
        self.fs_feedback = fs_feedback
        self.R_pid = _integer_ratio(self.fs_mech, fs_pid, "fs_pid")
        self.R_sense = _integer_ratio(self.fs_mech, fs_sense, "fs_sense")
        self.R_fb = _integer_ratio(self.fs_mech, fs_feedback, "fs_feedback")

        self.duty_cycle = float(cfg["duty_cycle"])
        self.N_on = enabled_steps(self.duty_cycle, self.R_fb)

        runtime = float(cfg["runtime"])
        if not isfinite(runtime) or runtime <= 0:
            raise ValueError(f"runtime must be finite and positive, got {runtime!r}")
        n_float = runtime / self.dt
        n_total = int(round(n_float))
        if abs(n_float - n_total) > 1e-9 * max(1.0, abs(n_float)):
            raise ValueError(
                f"runtime={runtime!r} is not an integer multiple of mechanic_dt={self.dt!r} "
                f"(N={n_float!r})"
            )
        self.N_total = n_total
        self.runtime = runtime

        initial_state = np.asarray(cfg["initial_state"], dtype=np.float64)
        if initial_state.shape != (2,) or not np.all(np.isfinite(initial_state)):
            raise ValueError(f"initial_state must be two finite floats, got {initial_state!r}")
        self.initial_state = initial_state.copy()

        self.a1 = float(cfg["a1"])
        self.a2 = float(cfg["a2"])
        self.a3 = float(cfg["a3"])
        self.pid_target = float(cfg["pid_target"])
        self.C0 = float(cfg["C0"])
        self.Cf = float(cfg["Cf"])
        self.gap = float(cfg["gap"])
        self.v_ref = float(cfg["v_ref"])
        if abs(self.initial_state[0]) >= self.gap:
            raise ValueError("initial displacement must satisfy |x0| < gap")

        # External acceleration input (m/s^2).
        self.extern_accel_amp = float(cfg["extern_accel_amp"])
        self.extern_accel_freq = float(cfg["extern_accel_freq"])
        if extern_accel is None:
            amp = self.extern_accel_amp
            freq = self.extern_accel_freq
            self._extern_accel_func = lambda t: amp * sin(2.0 * pi * freq * t)
        else:
            if not callable(extern_accel):
                raise TypeError("extern_accel must be callable or None")
            self._extern_accel_func = extern_accel

        # Thermal noise (one-sided ASD).  Explicit object wins over config.
        self.thermal_noise_asd = float(cfg["thermal_noise_asd"])
        self.noise_seed = int(cfg["noise_seed"])
        if thermal_noise is not None:
            self.thermal_noise = thermal_noise
        elif isfinite(self.thermal_noise_asd) and self.thermal_noise_asd > 0:
            self.thermal_noise = Noise(
                noise_power=self.thermal_noise_asd,
                sample_time=self.dt,
                mean=float(cfg["thermal_noise_mean"]),
                seed=self.noise_seed,
            )
        else:
            if self.thermal_noise_asd < 0 or not isfinite(self.thermal_noise_asd):
                raise ValueError(f"thermal_noise_asd must be finite and >= 0, got {self.thermal_noise_asd!r}")
            self.thermal_noise = None

        # Readout chain: C2V -> [optional readout noise] -> [optional ADC].
        self.readout_noise_asd = float(cfg["readout_noise_asd"])
        if readout_noise is not None:
            self.readout_noise = readout_noise
        elif self.readout_noise_asd > 0:
            self.readout_noise = Noise(
                noise_power=self.readout_noise_asd,
                sample_time=1.0 / fs_sense,
                mean=0.0,
                seed=int(cfg["readout_noise_seed"]),
            )
        else:
            if self.readout_noise_asd < 0 or not isfinite(self.readout_noise_asd):
                raise ValueError(
                    f"readout_noise_asd must be finite and >= 0, got {self.readout_noise_asd!r}"
                )
            self.readout_noise = None
        self.adc = adc
        self.readout = ReadoutChain(
            C0=self.C0, gap=self.gap, Cf=self.Cf, v_ref=self.v_ref,
            readout_noise=self.readout_noise, adc=adc,
        )

        # Controller (scheme A reduced P/I/D).
        self.controller = PIDController(self.a1, self.a2, self.a3, target=self.pid_target)

        # State and outputs.
        self.x = float(self.initial_state[0])
        self.v = float(self.initial_state[1])
        self._pid_cmd_hold = 0.0
        self._enabled_hold = False

        n_ticks = (self.N_total + self.R_pid - 1) // self.R_pid
        self.result = SystemResult(
            x=np.empty(self.N_total, dtype=np.float64),
            pid_cmd=np.empty(n_ticks, dtype=np.float64),
            v_meas=np.empty(n_ticks, dtype=np.float64),
            tick_index=np.empty(n_ticks, dtype=np.int64),
            final_state=None,
            metadata={},
            v=np.empty(self.N_total, dtype=np.float64) if self.diagnostics else None,
            elec_force=np.empty(self.N_total, dtype=np.float64) if self.diagnostics else None,
            feedback_accel=np.empty(self.N_total, dtype=np.float64) if self.diagnostics else None,
            thermal_noise=np.empty(self.N_total, dtype=np.float64) if self.diagnostics else None,
            enabled=np.empty(self.N_total, dtype=np.bool_) if self.diagnostics else None,
        )

        self._t0 = time.perf_counter()
        self._done = False
        self._process = self.env.process(self.run())

    def _forcing(self, t: float, x_stage: float) -> float:
        """Total acceleration at stage displacement ``x_stage`` (m/s^2)."""
        return self._extern_accel_func(t) + electrostatic_force(
            x_stage,
            self._pid_cmd_hold,
            self._enabled_hold,
            self.C0,
            self.gap,
            self.v_ref,
        ) / self.mass

    def run(self):
        """SimPy process: one mechanical micro-step per integer step ``n``."""
        dt = self.dt
        n_total = self.N_total
        res = self.result
        noise = self.thermal_noise
        controller = self.controller
        readout = self.readout
        R_pid = self.R_pid
        R_sense = self.R_sense
        R_fb = self.R_fb
        N_on = self.N_on

        x = self.x
        v = self.v
        pid_cmd = 0.0
        held_v_meas = 0.0
        enabled = feedback_enabled(0, R_fb, N_on)
        k = 0

        for n in range(n_total):
            t = n * dt
            snapshot_x = x

            self._pid_cmd_hold = pid_cmd
            self._enabled_hold = enabled

            if noise is not None:
                noise_sample = float(noise.next())
            else:
                noise_sample = 0.0

            res.x[n] = x
            if self.diagnostics:
                res.v[n] = v
                force = electrostatic_force(x, pid_cmd, enabled, self.C0, self.gap, self.v_ref)
                res.elec_force[n] = force
                res.feedback_accel[n] = force / self.mass
                res.thermal_noise[n] = noise_sample
                res.enabled[n] = enabled

            # 1) Mechanical (highest priority): RK4 with held command/phase.
            x, v = rk4_step(
                x, v, t, dt,
                self.mass, self.spring_coef, self.damping_coef,
                self._forcing, noise_sample,
            )

            # 2) Controller (second priority): snapshot-based sensing / PID tick.
            if n % R_sense == 0:
                held_v_meas = readout.measure(snapshot_x)
            if n % R_pid == 0:
                pid_cmd = controller.tick(held_v_meas, self.pid_target)
                res.tick_index[k] = n
                res.pid_cmd[k] = pid_cmd
                res.v_meas[k] = held_v_meas
                k += 1

            # 3) Feedback phase (last): enable state for the next micro-step.
            enabled = feedback_enabled(n + 1, R_fb, N_on)

            yield self.env.timeout(dt)

        self.x = x
        self.v = v
        self.result.final_state = np.array([x, v], dtype=np.float64)
        self.result.metadata["n_ticks_recorded"] = k
        self._finalize()

    def _finalize(self):
        if self._done:
            return
        self._done = True
        elapsed = time.perf_counter() - self._t0
        try:
            peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            peak_rss_kb = None
        meta = self.result.metadata
        meta.update({
            "backend": "python-simpy",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "simpy": getattr(simpy, "__version__", "unknown"),
            "wall_time_sec": elapsed,
            "peak_rss_kb": peak_rss_kb,
            "N_total": self.N_total,
            "n_ticks": int(self.result.tick_index.shape[0]),
            "dt_mech": self.dt,
            "fs_mech": self.fs_mech,
            "fs_pid": self.fs_pid,
            "fs_sense": self.fs_sense,
            "fs_feedback": self.fs_feedback,
            "R_pid": self.R_pid,
            "R_sense": self.R_sense,
            "R_fb": self.R_fb,
            "N_on": self.N_on,
            "duty_cycle": self.duty_cycle,
            "diagnostics_enabled": self.diagnostics,
            "thermal_noise_asd": self.thermal_noise_asd,
            "noise_seed": self.noise_seed,
            "readout_noise_asd": self.readout_noise_asd,
            "readout_noise_enabled": self.readout_noise is not None,
            "adc": type(self.readout.adc).__name__,
            "runtime": self.runtime,
            "final_state": [float(self.result.final_state[0]), float(self.result.final_state[1])],
            "config": copy.deepcopy(self.config),
        })
