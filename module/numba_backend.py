"""Numba-accelerated backend (P3).

Every physical/readout/control step is a separately compiled ``@njit``
function wrapping the *same* pure scalar formulas used by the Python
reference:

* Plant: ``plant_deriv``, ``rk4_stage_state``, ``rk4_combine``
* Sensor: ``c2v_voltage_value`` (+ optional readout-noise sample add)
* Controller: ``pid_tick_value``
* Actuator: ``electrostatic_force_value``, ``feedback_enabled_value``
* Excitation: ``sine_acceleration``

The compiled scheduler only orchestrates the integer phase table and calls
those module kernels; it never redefines a physical formula.  Thermal noise
is passed in explicitly as a pre-generated PCG64 block (one-sided ASD
convention preserved).  The baseline readout noise is disabled and the ADC is
pass-through; custom Python callables/ADC objects are rejected with a clear
``NotImplementedError`` rather than silently ignored.

Default outputs and the diagnostics switch are identical to the Python
reference.  ``run_numba`` returns the same :class:`SystemResult` type.
"""
import time

import numpy as np
from numba import njit

from .actuator import electrostatic_force_value, feedback_enabled_value
from .controller import pid_tick_value
from .excitation import sine_acceleration
from .model import ClosedLoopModel
from .plant import plant_deriv, rk4_stage_state, rk4_combine
from .sensor import c2v_voltage_value

# One compiled kernel per pure module function (single source of formulas).
plant_deriv_jit = njit(cache=False)(plant_deriv)
rk4_stage_state_jit = njit(cache=False)(rk4_stage_state)
rk4_combine_jit = njit(cache=False)(rk4_combine)
electrostatic_force_jit = njit(cache=False)(electrostatic_force_value)
feedback_enabled_jit = njit(cache=False)(feedback_enabled_value)
c2v_voltage_jit = njit(cache=False)(c2v_voltage_value)
pid_tick_jit = njit(cache=False)(pid_tick_value)
sine_acceleration_jit = njit(cache=False)(sine_acceleration)


@njit(cache=False)
def closed_loop_kernel(
    n_total,
    dt,
    R_pid,
    R_sense,
    R_fb,
    N_on,
    enable_feedback,
    enable_pid,
    mass,
    spring_coef,
    damping_coef,
    x0,
    v0,
    a1,
    a2,
    a3,
    target,
    C0,
    Cf,
    gap,
    v_ref,
    amp,
    freq,
    noise_samples,
    use_noise,
    readout_noise_samples,
    use_readout_noise,
    record_diag,
    x_out,
    pid_out,
    vmeas_out,
    tick_out,
    final_state,
    v_out,
    force_out,
    facc_out,
    thermal_out,
    enabled_out,
):
    """Compiled scheduler: integer causal order, second-half duty.

    Array outputs are preallocated by the caller.  Diagnostic arrays have
    length 0 when ``record_diag`` is False (never accessed in that case).
    """
    x = x0
    v = v0
    pid_cmd = 0.0
    held_v = 0.0
    e_prev = 0.0
    i_state = 0.0
    enabled = False
    if enable_feedback:
        enabled = feedback_enabled_jit(0, R_fb, N_on)
    k_tick = 0

    for n in range(n_total):
        t = n * dt
        snapshot_x = x

        if use_noise:
            noise_sample = noise_samples[n]
        else:
            noise_sample = 0.0

        x_out[n] = x
        if record_diag:
            v_out[n] = v
            if enable_feedback:
                fval = electrostatic_force_jit(x, pid_cmd, enabled, C0, gap, v_ref)
            else:
                fval = 0.0
            force_out[n] = fval
            facc_out[n] = fval / mass
            thermal_out[n] = noise_sample
            enabled_out[n] = enabled

        # 1) Mechanical RK4 (module formulas called at each stage).
        a_total = sine_acceleration_jit(t, amp, freq)
        if enable_feedback:
            a_total = a_total + electrostatic_force_jit(x, pid_cmd, enabled, C0, gap, v_ref) / mass
        k1x, k1v = plant_deriv_jit(x, v, a_total, mass, spring_coef, damping_coef)

        x2, v2 = rk4_stage_state_jit(x, v, k1x, k1v, dt, 0.5)
        a_total = sine_acceleration_jit(t + dt * 0.5, amp, freq)
        if enable_feedback:
            a_total = a_total + electrostatic_force_jit(x2, pid_cmd, enabled, C0, gap, v_ref) / mass
        k2x, k2v = plant_deriv_jit(x2, v2, a_total, mass, spring_coef, damping_coef)

        x3, v3 = rk4_stage_state_jit(x, v, k2x, k2v, dt, 0.5)
        a_total = sine_acceleration_jit(t + dt * 0.5, amp, freq)
        if enable_feedback:
            a_total = a_total + electrostatic_force_jit(x3, pid_cmd, enabled, C0, gap, v_ref) / mass
        k3x, k3v = plant_deriv_jit(x3, v3, a_total, mass, spring_coef, damping_coef)

        x4, v4 = rk4_stage_state_jit(x, v, k3x, k3v, dt, 1.0)
        a_total = sine_acceleration_jit(t + dt, amp, freq)
        if enable_feedback:
            a_total = a_total + electrostatic_force_jit(x4, pid_cmd, enabled, C0, gap, v_ref) / mass
        k4x, k4v = plant_deriv_jit(x4, v4, a_total, mass, spring_coef, damping_coef)

        x, v = rk4_combine_jit(
            x, v, dt,
            k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v,
            noise_sample,
        )

        # 2) Controller: snapshot-based sensing, PID tick, apply from n+1.
        if enable_pid:
            if n % R_sense == 0:
                v_read = c2v_voltage_jit(snapshot_x, C0, gap, Cf, v_ref)
                if use_readout_noise:
                    v_read = v_read + readout_noise_samples[n // R_sense]
                held_v = v_read
            if n % R_pid == 0:
                pid_cmd, e_prev, i_state = pid_tick_jit(
                    e_prev, i_state, held_v, target, a1, a2, a3
                )
                tick_out[k_tick] = n
                pid_out[k_tick] = pid_cmd
                vmeas_out[k_tick] = held_v
                k_tick += 1
        else:
            pid_cmd = 0.0

        # 3) Feedback phase for the next micro-step.
        if enable_feedback:
            enabled = feedback_enabled_jit(n + 1, R_fb, N_on)
        else:
            enabled = False

    final_state[0] = x
    final_state[1] = v


def _numba_version():
    try:
        import numba
        return numba.__version__
    except Exception:
        return "unknown"


def run_numba(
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
):
    """Run the compiled closed loop; returns :class:`module.model.SystemResult`.

    Model/config validation, output allocation and metadata use the same
    ``ClosedLoopModel`` as the Python references; only the stepping loop is
    the compiled ``closed_loop_kernel``.
    """
    t_total0 = time.perf_counter()
    if extern_accel is not None:
        raise NotImplementedError(
            "numba backend supports only the default sine external acceleration"
        )
    if readout_noise is not None:
        raise NotImplementedError(
            "numba backend supports readout noise through readout_noise_asd only"
        )
    if adc is not None:
        from .sensor import PassThroughADC
        if not isinstance(adc, PassThroughADC):
            raise NotImplementedError(
                "numba backend supports only pass-through ADC (baseline)"
            )
    if controller is not None or command_quantizer is not None:
        raise NotImplementedError(
            "numba backend supports only the built-in reduced P/I/D controller "
            "and identity command quantizer; use the Python references for "
            "custom controllers/quantizers"
        )

    model = ClosedLoopModel(
        config,
        thermal_noise=thermal_noise,
        thermal_noise_samples=thermal_noise_samples,
        diagnostics=diagnostics,
        adc=None,
        readout_noise=None,
        enable_feedback=enable_feedback,
        enable_pid=enable_pid,
        backend_label="numba",
    )
    if not model._use_sine:
        raise NotImplementedError(
            "numba backend supports only the default sine external acceleration"
        )

    n_total = model.N_total
    res = model.result

    # Thermal noise: explicit array > Noise object (PCG64 chunk) > zero.
    gen_t0 = time.perf_counter()
    use_noise = False
    noise_block = np.empty(0, dtype=np.float64)
    if model._noise_samples is not None:
        noise_block = np.ascontiguousarray(model._noise_samples[:n_total], dtype=np.float64)
        use_noise = True
        noise_source = "explicit_samples"
    elif model.thermal_noise is not None:
        noise_block = model.thermal_noise.fill_normal_chunk(n_total)
        use_noise = True
        noise_source = "pcg64_chunk"
    else:
        noise_source = "none"

    use_readout_noise = False
    readout_block = np.empty(0, dtype=np.float64)
    if model.readout_noise is not None:
        n_sense = (n_total + model.R_sense - 1) // model.R_sense
        readout_block = model.readout_noise.fill_normal_chunk(n_sense)
        use_readout_noise = True
    noise_gen_sec = time.perf_counter() - gen_t0

    if model.diagnostics:
        v_out = res.v
        force_out = res.elec_force
        facc_out = res.feedback_accel
        thermal_out = res.thermal_noise
        enabled_out = res.enabled
    else:
        v_out = np.empty(0, dtype=np.float64)
        force_out = np.empty(0, dtype=np.float64)
        facc_out = np.empty(0, dtype=np.float64)
        thermal_out = np.empty(0, dtype=np.float64)
        enabled_out = np.empty(0, dtype=np.bool_)

    final_state = np.empty(2, dtype=np.float64)

    t0 = time.perf_counter()
    closed_loop_kernel(
        n_total,
        model.dt,
        model.R_pid,
        model.R_sense,
        model.R_fb,
        model.N_on,
        model.enable_feedback,
        model.enable_pid,
        model.mass,
        model.spring_coef,
        model.damping_coef,
        float(model.initial_state[0]),
        float(model.initial_state[1]),
        model.a1,
        model.a2,
        model.a3,
        model.pid_target,
        model.C0,
        model.Cf,
        model.gap,
        model.v_ref,
        model.extern_accel_amp,
        model.extern_accel_freq,
        noise_block,
        use_noise,
        readout_block,
        use_readout_noise,
        model.diagnostics,
        res.x,
        res.pid_cmd,
        res.v_meas,
        res.tick_index,
        final_state,
        v_out,
        force_out,
        facc_out,
        thermal_out,
        enabled_out,
    )
    kernel_time = time.perf_counter() - t0

    model.x = float(final_state[0])
    model.v = float(final_state[1])
    model._next_n = n_total
    model._tick_k = int(res.pid_cmd.shape[0]) if model.enable_pid else 0
    res.final_state = final_state
    result = model.finalize()
    meta = result.metadata
    meta["kernel_time_sec"] = kernel_time
    meta["noise_generation_sec"] = noise_gen_sec
    meta["total_wall_time_sec"] = time.perf_counter() - t_total0
    meta["wall_time_sec"] = kernel_time
    meta["numba_version"] = _numba_version()
    meta["noise_block"] = noise_source
    return result


def warmup_numba():
    """Compile the kernel (and helper dispatchers) using a tiny config.

    Returns the wall time of the first (cold) JIT call in seconds.
    """
    dt = 1.0 / 4.096e6
    cfg = {
        "runtime": 2 * dt,
        "mechanic_dt": dt,
        "samp_rate": 128000.0,
        "mass": 2.5e-5,
        "spring_coef": 859.1382065499873,
        "damping_coef": 0.002526815470516618,
        "a1": 9.0,
        "a2": 28.0,
        "a3": 1.667,
        "C0": 50.8e-12,
        "Cf": 11e-12,
        "gap": 1.545e-6,
        "v_ref": 4.0,
        "thermal_noise_asd": 0.0,
    }
    t0 = time.perf_counter()
    run_numba(cfg)
    return time.perf_counter() - t0
