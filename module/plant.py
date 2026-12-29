"""Pure scalar plant core: spring-damper mechanical system advanced with RK4.

This module owns the mechanical state ``(x, v)`` and the RK4 integration
detail.  It has no SimPy, logging, file or global-state dependency.  The
forcing is passed in explicitly as a callable ``forcing(t, x) -> a_total`` so
that the orchestrator can compose the external acceleration and the
state-dependent electrostatic feedback without the plant importing the
actuator module.

Noise convention (frozen): the thermal noise sample is a white acceleration
sample added *after* the RK4 stage average and before the velocity update::

    v_{n+1} = v_n + dt * (avg_dv + noise_sample)

which reproduces the semantics of the legacy ``SpringDampingSystem``.
"""
from math import isfinite


def validate_plant_params(mass: float, spring_coef: float, damping_coef: float, dt: float) -> None:
    """Validate mechanical parameters, raising ``ValueError`` on bad input."""
    for name, value in (
        ("mass", mass),
        ("spring_coef", spring_coef),
        ("damping_coef", damping_coef),
        ("dt", dt),
    ):
        if not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    if mass <= 0:
        raise ValueError(f"mass must be positive, got {mass!r}")
    if spring_coef < 0:
        raise ValueError(f"spring_coef must be non-negative, got {spring_coef!r}")
    if damping_coef < 0:
        raise ValueError(f"damping_coef must be non-negative, got {damping_coef!r}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt!r}")


def plant_deriv(x: float, v: float, a_total: float, mass: float, spring_coef: float, damping_coef: float):
    """State derivative ``(dx/dt, dv/dt)`` of the spring-damper plant."""
    return v, a_total - (spring_coef * x + damping_coef * v) / mass


def rk4_stage_state(x: float, v: float, kx: float, kv: float, dt: float, factor: float):
    """Intermediate RK4 state: ``(x, v) + factor * dt * (kx, kv)``."""
    return x + kx * dt * factor, v + kv * dt * factor


def rk4_combine(
    x: float,
    v: float,
    dt: float,
    k1x: float,
    k1v: float,
    k2x: float,
    k2v: float,
    k3x: float,
    k3v: float,
    k4x: float,
    k4v: float,
    noise_sample: float = 0.0,
):
    """Combine the four RK4 stage derivatives and advance ``(x, v)``.

    The thermal noise sample is added to the averaged acceleration derivative
    before multiplying by ``dt`` (frozen step-end injection semantics).
    """
    avg_dx = (k1x + 2 * k2x + 2 * k3x + k4x) / 6
    avg_dv = (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    x_new = x + dt * avg_dx
    v_new = v + dt * (avg_dv + noise_sample)
    return x_new, v_new


def rk4_step(
    x: float,
    v: float,
    t: float,
    dt: float,
    mass: float,
    spring_coef: float,
    damping_coef: float,
    forcing,
    noise_sample: float = 0.0,
):
    """Advance ``(x, v)`` by one mechanical micro-step using RK4.

    Args:
        x, v: current mechanical state.
        t: absolute time of the step start, seconds.
        dt: mechanical time step, seconds.
        mass, spring_coef, damping_coef: mechanical parameters.
        forcing: callable ``forcing(t, x) -> a_total`` giving the total
            acceleration at time ``t`` and stage displacement ``x``.
        noise_sample: thermal acceleration sample injected after the RK4
            average, in m/s^2.

    Returns:
        ``(x_new, v_new)`` as floats.
    """
    for name, value in (("x", x), ("v", v), ("t", t), ("noise_sample", noise_sample)):
        if not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")

    k1x, k1v = plant_deriv(x, v, forcing(t, x), mass, spring_coef, damping_coef)

    x2, v2 = rk4_stage_state(x, v, k1x, k1v, dt, 0.5)
    k2x, k2v = plant_deriv(x2, v2, forcing(t + dt * 0.5, x2), mass, spring_coef, damping_coef)

    x3, v3 = rk4_stage_state(x, v, k2x, k2v, dt, 0.5)
    k3x, k3v = plant_deriv(x3, v3, forcing(t + dt * 0.5, x3), mass, spring_coef, damping_coef)

    x4, v4 = rk4_stage_state(x, v, k3x, k3v, dt, 1.0)
    k4x, k4v = plant_deriv(x4, v4, forcing(t + dt, x4), mass, spring_coef, damping_coef)

    return rk4_combine(
        x, v, dt,
        k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v,
        noise_sample,
    )
