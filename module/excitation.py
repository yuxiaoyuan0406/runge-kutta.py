"""Pure scalar external excitation helpers (shared by Python and Numba)."""
from math import sin, pi


def sine_acceleration(t: float, amp: float, freq: float) -> float:
    """External sine acceleration input a(t) = amp * sin(2*pi*freq*t) [m/s^2]."""
    return amp * sin(2.0 * pi * freq * t)
