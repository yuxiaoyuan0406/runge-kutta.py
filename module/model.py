"""Pure scalar closed-loop model and the SimPy-free reference runner (P2).

``ClosedLoopModel`` owns the stepping logic and calls only pure module
functions (plant RK4, C2V readout chain, reduced P/I/D, actuator force, noise
transform).  It has no SimPy dependency and no file/log dependency.

``module.System`` (Python/SimPy reference) and ``run_scalar`` (pure scalar
reference) both drive the *same* ``ClosedLoopModel.step()`` — only the outer
time loop differs — so the frozen V1.3 semantics cannot drift between them.

Frozen integer causal order for mechanical micro-step ``n``::

    Mechanical (uses held pid_cmd and enabled(n))
      -> Controller (sense on n % R_sense == 0; PID tick on n % R_pid == 0;
         new pid_cmd effective from step n+1)
      -> Feedback phase (enabled(n+1) for the next micro-step)
"""
from dataclasses import dataclass, field
from math import isfinite, sin, pi
import copy
import platform
import resource
import time
from typing import Optional

import numpy as np

from .actuator import electrostatic_force, feedback_enabled, enabled_steps
from .controller import PIDController
from .diagnostics import get_diag_save
from .excitation import sine_acceleration
from .noise import Noise
from .plant import rk4_step, validate_plant_params
from .sensor import ReadoutChain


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
    "thermal_noise_asd": 0.0,      # one-sided ASD; benchmark config overrides
    "thermal_noise_mean": 0.0,
    "noise_seed": 9784,
    "readout_noise_asd": 0.0,      # baseline disabled
    "readout_noise_seed": 9785,
    "enable_feedback": True,       # electrostatic feedback force enabled?
    "enable_pid": True,            # controller ticks enabled?
}


@dataclass
class SystemResult:
    """Result object returned by the reference closed loops."""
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


class ClosedLoopModel:
    """SimPy-free closed-loop core executing one integer micro-step at a time."""

    def __init__(
        self,
        config: dict,
        extern_accel=None,
        thermal_noise=None,
        thermal_noise_samples=None,
        diagnostics=None,
        adc=None,
        readout_noise=None,
        enable_feedback=None,
        enable_pid=None,
        controller=None,
        command_quantizer=None,
        backend_label: str = "python-scalar",
    ) -> None:
        self.config = copy.deepcopy(dict(config))
        cfg = dict(self.config)

        missing = [key for key in _REQUIRED_CONFIG_KEYS if key not in cfg]
        if missing:
            raise KeyError(
                "closed-loop config is missing required keys: " + ", ".join(missing)
            )
        for key, default in _BENCHMARK_EXTRA_DEFAULTS.items():
            cfg.setdefault(key, default)

        self.backend_label = backend_label
        if diagnostics is None:
            diagnostics = get_diag_save()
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
        for name, value in (("a1", self.a1), ("a2", self.a2), ("a3", self.a3),
                            ("pid_target", self.pid_target), ("C0", self.C0),
                            ("Cf", self.Cf), ("gap", self.gap), ("v_ref", self.v_ref)):
            if not isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if abs(self.initial_state[0]) >= self.gap:
            raise ValueError("initial displacement must satisfy |x0| < gap")

        # Feature switches (open-loop / diagnostics sub-models).
        if enable_feedback is None:
            enable_feedback = cfg["enable_feedback"]
        if enable_pid is None:
            enable_pid = cfg["enable_pid"]
        self.enable_feedback = bool(enable_feedback)
        self.enable_pid = bool(enable_pid)
        # Normalize config snapshot with effective switches.
        self.config["enable_feedback"] = self.enable_feedback
        self.config["enable_pid"] = self.enable_pid

        # External acceleration input (m/s^2).
        self.extern_accel_amp = float(cfg["extern_accel_amp"])
        self.extern_accel_freq = float(cfg["extern_accel_freq"])
        if extern_accel is None:
            self._use_sine = True
            self._extern_accel_func = None
        else:
            if not callable(extern_accel):
                raise TypeError("extern_accel must be callable or None")
            self._use_sine = False
            self._extern_accel_func = extern_accel

        # Thermal noise: explicit sample array > Noise object > config ASD.
        self.thermal_noise_asd = float(cfg["thermal_noise_asd"])
        self.noise_seed = int(cfg["noise_seed"])
        if thermal_noise_samples is not None and thermal_noise is not None:
            raise ValueError("pass either thermal_noise or thermal_noise_samples, not both")
        self._noise_samples = None
        if thermal_noise_samples is not None:
            arr = np.asarray(thermal_noise_samples, dtype=np.float64)
            if arr.ndim != 1 or arr.shape[0] < self.N_total:
                raise ValueError(
                    f"thermal_noise_samples must be 1-D with at least N={self.N_total} "
                    f"samples, got shape {arr.shape!r}"
                )
            if not np.all(np.isfinite(arr[:self.N_total])):
                raise ValueError("thermal_noise_samples contains NaN/Inf")
            self._noise_samples = arr
            self.thermal_noise = None
            self.noise_source = "explicit_samples"
        elif thermal_noise is not None:
            self.thermal_noise = thermal_noise
            self.noise_source = "noise_object"
        elif isfinite(self.thermal_noise_asd) and self.thermal_noise_asd > 0:
            self.thermal_noise = Noise(
                noise_power=self.thermal_noise_asd,
                sample_time=self.dt,
                mean=float(cfg["thermal_noise_mean"]),
                seed=self.noise_seed,
            )
            self.noise_source = "noise_object"
        else:
            if self.thermal_noise_asd < 0 or not isfinite(self.thermal_noise_asd):
                raise ValueError(
                    f"thermal_noise_asd must be finite and >= 0, got {self.thermal_noise_asd!r}"
                )
            self.thermal_noise = None
            self.noise_source = "none"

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

        # Controller (scheme A reduced P/I/D by default) + optional command
        # quantizer/mapper between controller output and actuator command.
        # The scheduler only relies on the uniform ``tick(measurement, target)``
        # protocol, so future FSM/quantized controllers can be plugged in
        # without touching Plant/Actuator/Scheduler.
        if controller is None:
            self.controller = PIDController(
                self.a1, self.a2, self.a3, target=self.pid_target
            )
            self.controller_name = "PIDController"
        else:
            if not callable(getattr(controller, "tick", None)):
                raise TypeError("controller must provide a callable tick(measurement, target)")
            self.controller = controller
            self.controller_name = type(controller).__name__
        self._custom_controller = controller is not None

        self.command_quantizer = command_quantizer
        if command_quantizer is None:
            self._quantizer_callable = None
            self.command_quantizer_name = "identity"
        else:
            if callable(command_quantizer):
                quantizer_fn = command_quantizer
            elif callable(getattr(command_quantizer, "quantize", None)):
                quantizer_fn = command_quantizer.quantize
            elif callable(getattr(command_quantizer, "map", None)):
                quantizer_fn = command_quantizer.map
            else:
                raise TypeError(
                    "command_quantizer must be callable or provide quantize()/map()"
                )
            self._quantizer_callable = quantizer_fn
            self.command_quantizer_name = type(command_quantizer).__name__
        self._custom_command_quantizer = command_quantizer is not None

        # State.
        self.x = float(self.initial_state[0])
        self.v = float(self.initial_state[1])
        self.pid_cmd = 0.0
        self._actuator_cmd = 0.0
        self.held_v_meas = 0.0
        self.enabled = feedback_enabled(0, self.R_fb, self.N_on) if self.enable_feedback else False
        self._pid_cmd_hold = 0.0
        self._enabled_hold = False
        self._next_n = 0
        self._tick_k = 0
        self._done = False

        n_ticks = ((self.N_total + self.R_pid - 1) // self.R_pid) if self.enable_pid else 0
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

    def _forcing(self, t: float, x_stage: float) -> float:
        """Total acceleration at stage displacement ``x_stage`` (m/s^2)."""
        if self._use_sine:
            a_total = sine_acceleration(t, self.extern_accel_amp, self.extern_accel_freq)
        else:
            a_total = self._extern_accel_func(t)
        if self.enable_feedback:
            a_total = a_total + electrostatic_force(
                x_stage,
                self._pid_cmd_hold,
                self._enabled_hold,
                self.C0,
                self.gap,
                self.v_ref,
            ) / self.mass
        return a_total

    def step(self) -> None:
        """Execute the next mechanical micro-step (frozen causal order)."""
        if self._done:
            raise RuntimeError("simulation already finalized")
        n = self._next_n
        if n >= self.N_total:
            raise RuntimeError("all mechanical steps already executed")
        dt = self.dt
        res = self.result
        t = n * dt
        x = self.x
        v = self.v
        pid_cmd = self.pid_cmd
        actuator_cmd = self._actuator_cmd
        enabled = self.enabled

        snapshot_x = x
        self._pid_cmd_hold = actuator_cmd
        self._enabled_hold = enabled

        if self._noise_samples is not None:
            noise_sample = float(self._noise_samples[n])
        elif self.thermal_noise is not None:
            noise_sample = float(self.thermal_noise.next())
        else:
            noise_sample = 0.0
        if not isfinite(noise_sample):
            raise ValueError(f"thermal noise sample is not finite at step {n}: {noise_sample!r}")

        res.x[n] = x
        if self.diagnostics:
            res.v[n] = v
            force = (
                electrostatic_force(x, actuator_cmd, enabled, self.C0, self.gap, self.v_ref)
                if self.enable_feedback
                else 0.0
            )
            res.elec_force[n] = force
            res.feedback_accel[n] = force / self.mass
            res.thermal_noise[n] = noise_sample
            res.enabled[n] = enabled

        # 1) Mechanical (highest priority).
        x_new, v_new = rk4_step(
            x, v, t, dt,
            self.mass, self.spring_coef, self.damping_coef,
            self._forcing, noise_sample,
        )
        if not (isfinite(x_new) and isfinite(v_new)):
            raise ValueError(f"mechanical state became non-finite at step {n + 1}")
        if abs(x_new) >= self.gap:
            raise ValueError(
                f"mechanical displacement exceeded |x| < gap at step {n + 1}: "
                f"x={x_new!r}, gap={self.gap!r}"
            )
        x, v = x_new, v_new

        # 2) Controller (second priority): snapshot-based sensing / PID tick.
        if self.enable_pid:
            if n % self.R_sense == 0:
                self.held_v_meas = self.readout.measure(snapshot_x)
            if n % self.R_pid == 0:
                pid_cmd = self.controller.tick(self.held_v_meas, self.pid_target)
                if not isinstance(pid_cmd, (int, float, np.floating, np.integer)):
                    raise TypeError(
                        f"controller.tick must return a real number, got {pid_cmd!r}"
                    )
                pid_cmd = float(pid_cmd)
                if not isfinite(pid_cmd):
                    raise ValueError(f"controller output is not finite at step {n}: {pid_cmd!r}")
                if self._quantizer_callable is not None:
                    actuator_cmd = self._quantizer_callable(pid_cmd)
                    if not isinstance(actuator_cmd, (int, float, np.floating, np.integer)):
                        raise TypeError(
                            "command_quantizer must return a real number, "
                            f"got {actuator_cmd!r}"
                        )
                    actuator_cmd = float(actuator_cmd)
                    if not isfinite(actuator_cmd):
                        raise ValueError(
                            f"quantized actuator command is not finite at step {n}: "
                            f"{actuator_cmd!r}"
                        )
                else:
                    actuator_cmd = pid_cmd
                k = self._tick_k
                res.tick_index[k] = n
                res.pid_cmd[k] = pid_cmd
                res.v_meas[k] = self.held_v_meas
                self._tick_k = k + 1
        else:
            pid_cmd = 0.0
            actuator_cmd = 0.0

        # 3) Feedback phase (last): enable state for the next micro-step.
        self.enabled = feedback_enabled(n + 1, self.R_fb, self.N_on) if self.enable_feedback else False

        self.x = x
        self.v = v
        self.pid_cmd = pid_cmd
        self._actuator_cmd = actuator_cmd
        self._next_n = n + 1

    def finalize(self) -> SystemResult:
        """Finalize state, metadata and return the result object."""
        if self._done:
            return self.result
        if self._next_n != self.N_total:
            raise RuntimeError(
                f"cannot finalize before all steps: executed {self._next_n}/{self.N_total}"
            )
        self._done = True
        self.result.final_state = np.array([self.x, self.v], dtype=np.float64)
        elapsed = time.perf_counter() - self._t0
        try:
            peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            peak_rss_kb = None
        meta = self.result.metadata
        meta.update({
            "backend": self.backend_label,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "simpy": _simpy_version(),
            "wall_time_sec": elapsed,
            "peak_rss_kb": peak_rss_kb,
            "N_total": self.N_total,
            "n_ticks": int(self.result.tick_index.shape[0]),
            "n_ticks_recorded": int(self._tick_k),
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
            "noise_source": self.noise_source,
            "readout_noise_asd": self.readout_noise_asd,
            "readout_noise_enabled": self.readout_noise is not None,
            "adc": type(self.readout.adc).__name__,
            "enable_feedback": self.enable_feedback,
            "enable_pid": self.enable_pid,
            "controller": self.controller_name,
            "command_quantizer": self.command_quantizer_name,
            "custom_controller": bool(self._custom_controller),
            "custom_command_quantizer": bool(self._custom_command_quantizer),
            "runtime": self.runtime,
            "final_state": [float(self.result.final_state[0]), float(self.result.final_state[1])],
            "config": copy.deepcopy(self.config),
        })
        return self.result


def _simpy_version() -> str:
    try:
        import simpy
        return getattr(simpy, "__version__", "unknown")
    except Exception:
        return "not-installed"


def run_scalar(
    config: dict,
    extern_accel=None,
    thermal_noise=None,
    thermal_noise_samples=None,
    diagnostics=None,
    adc=None,
    readout_noise=None,
    enable_feedback=None,
    enable_pid=None,
    controller=None,
    command_quantizer=None,
) -> SystemResult:
    """Pure scalar (SimPy-free) reference runner.

    Calls the same ``ClosedLoopModel.step()`` as the Python/SimPy reference;
    only the outer time loop is a plain ``for`` loop here.
    """
    model = ClosedLoopModel(
        config,
        extern_accel=extern_accel,
        thermal_noise=thermal_noise,
        thermal_noise_samples=thermal_noise_samples,
        diagnostics=diagnostics,
        adc=adc,
        readout_noise=readout_noise,
        enable_feedback=enable_feedback,
        enable_pid=enable_pid,
        controller=controller,
        command_quantizer=command_quantizer,
        backend_label="python-scalar",
    )
    for _ in range(model.N_total):
        model.step()
    return model.finalize()
