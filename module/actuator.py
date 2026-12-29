"""Pure scalar actuator core: real electrostatic force with duty gating.

Frozen semantics (task book section 5.4)::

    u_c = pid_cmd   if enabled else 0
    F_t = [C0 / (2 * gap)] * (v_ref - u_c)^2 / (1 - x / gap)^2
    F_b = [C0 / (2 * gap)] * (u_c + v_ref)^2 / (1 + x / gap)^2
    F_es = F_t - F_b

Disabling only removes the control drive; the residual force caused by
``v_ref`` on the two plates is kept whenever ``x != 0``.  The unit of the
returned force is newton.
"""
from math import isfinite


def electrostatic_force_value(
    x: float,
    pid_cmd: float,
    enabled: bool,
    C0: float,
    gap: float,
    v_ref: float,
) -> float:
    """Validation-free numeric core of the real plate force (Numba-compatible)."""
    u_c = pid_cmd if enabled else 0.0
    u = x / gap
    coef = 0.5 * C0 / gap
    F_t = coef * (v_ref - u_c) ** 2 / (1 - u) ** 2
    F_b = coef * (u_c + v_ref) ** 2 / (1 + u) ** 2
    return F_t - F_b


def electrostatic_force(
    x: float,
    pid_cmd: float,
    enabled: bool,
    C0: float,
    gap: float,
    v_ref: float,
) -> float:
    """Real top/bottom plate electrostatic force, in newtons."""
    for name, value in (("x", x), ("pid_cmd", pid_cmd), ("C0", C0), ("gap", gap), ("v_ref", v_ref)):
        if not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    if C0 <= 0:
        raise ValueError(f"C0 must be positive, got {C0!r}")
    if gap <= 0:
        raise ValueError(f"gap must be positive, got {gap!r}")
    if abs(x) >= gap:
        raise ValueError(f"|x| must be < gap to keep the parallel-plate model finite, got x={x!r}, gap={gap!r}")
    return electrostatic_force_value(x, pid_cmd, enabled, C0, gap, v_ref)


def feedback_enabled_value(n: int, R_fb: int, N_on: int) -> bool:
    """Validation-free integer duty phase predicate (Numba-compatible)."""
    return (n % R_fb) >= (R_fb - N_on)


def feedback_enabled(n: int, R_fb: int, N_on: int) -> bool:
    """Integer duty phase: feedback enabled in the *second* half of a period.

    ``enabled_for_step(n) = ((n % R_fb) >= (R_fb - N_on))``
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if not isinstance(R_fb, int) or R_fb <= 0:
        raise ValueError(f"R_fb must be a positive integer, got {R_fb!r}")
    if not isinstance(N_on, int) or not (0 <= N_on <= R_fb):
        raise ValueError(f"N_on must satisfy 0 <= N_on <= R_fb, got N_on={N_on!r}, R_fb={R_fb!r}")
    return feedback_enabled_value(n, R_fb, N_on)


def enabled_steps(duty_cycle: float, R_fb: int) -> int:
    """``N_on = round(duty_cycle * R_fb)`` with validation."""
    if not isinstance(R_fb, int) or R_fb <= 0:
        raise ValueError(f"R_fb must be a positive integer, got {R_fb!r}")
    if not isinstance(duty_cycle, (int, float)) or not isfinite(duty_cycle) or not (0.0 <= duty_cycle <= 1.0):
        raise ValueError(f"duty_cycle must be in [0, 1], got {duty_cycle!r}")
    return int(round(duty_cycle * R_fb))
