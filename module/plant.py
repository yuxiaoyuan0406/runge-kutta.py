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

    x2 = x + k1x * dt / 2
    v2 = v + k1v * dt / 2
    k2x, k2v = plant_deriv(x2, v2, forcing(t + dt / 2, x2), mass, spring_coef, damping_coef)

    x3 = x + k2x * dt / 2
    v3 = v + k2v * dt / 2
    k3x, k3v = plant_deriv(x3, v3, forcing(t + dt / 2, x3), mass, spring_coef, damping_coef)

    x4 = x + k3x * dt
    v4 = v + k3v * dt
    k4x, k4v = plant_deriv(x4, v4, forcing(t + dt, x4), mass, spring_coef, damping_coef)

    avg_dx = (k1x + 2 * k2x + 2 * k3x + k4x) / 6
    avg_dv = (k1v + 2 * k2v + 2 * k3v + k4v) / 6

    x_new = x + dt * avg_dx
    v_new = v + dt * (avg_dv + noise_sample)
    return x_new, v_new
