"""Pure scalar controller core: reduced continuous-output P/I/D (V1.3).

Frozen difference equations (see task book section 5.3)::

    e_k      = measurement - target
    diff_k   = e_k - e_prev
    I_state  = I_state + e_prev
    out      = a1 * e_k + a2 * diff_k + a3 * I_state
    e_prev   = e_k

``a4/a5/b1/b2`` and the higher-order integrator states ``inter1/inter2`` are
discarded.  The difference term is intentionally not divided by ``dt`` and the
integral keeps the legacy ``I += e_prev`` timing; the coefficients were tuned
for the 128 kHz control rate.
"""
from math import isfinite


def pid_tick_value(
    e_prev: float,
    i_state: float,
    measurement: float,
    target: float,
    a1: float,
    a2: float,
    a3: float,
):
    """Validation-free one-tick P/I/D core (Numba-compatible)."""
    e_k = measurement - target
    diff_k = e_k - e_prev
    i_new = i_state + e_prev
    out = a1 * e_k + a2 * diff_k + a3 * i_new
    return out, e_k, i_new


def pid_tick(
    e_prev: float,
    i_state: float,
    measurement: float,
    target: float,
    a1: float,
    a2: float,
    a3: float,
):
    """One controller tick.

    Returns:
        ``(out, e_new, i_new)``
    """
    for name, value in (
        ("e_prev", e_prev),
        ("i_state", i_state),
        ("measurement", measurement),
        ("target", target),
        ("a1", a1),
        ("a2", a2),
        ("a3", a3),
    ):
        if not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")

    return pid_tick_value(e_prev, i_state, measurement, target, a1, a2, a3)


class PIDController:
    """Reduced continuous-output P/I/D controller (scheme A, V1.3 frozen)."""

    def __init__(self, a1: float, a2: float, a3: float, target: float = 0.0):
        for name, value in (("a1", a1), ("a2", a2), ("a3", a3), ("target", target)):
            if not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.target = target
        self.reset()

    def reset(self):
        """Clear ``e_prev``, ``I_state`` and ``out`` (parameters unchanged)."""
        self.e_prev = 0.0
        self.i_state = 0.0
        self.out = 0.0
        return self

    def tick(self, measurement: float, target=None) -> float:
        """Update the controller with one measurement, return ``pid_cmd``."""
        if target is None:
            target = self.target
        out, e_prev, i_state = pid_tick(
            self.e_prev, self.i_state, measurement, target, self.a1, self.a2, self.a3
        )
        self.e_prev = e_prev
        self.i_state = i_state
        self.out = out
        return out

    def get_state(self) -> dict:
        """Return a copy of the controller state."""
        return {
            "e_prev": self.e_prev,
            "i_state": self.i_state,
            "out": self.out,
            "a1": self.a1,
            "a2": self.a2,
            "a3": self.a3,
            "target": self.target,
        }
