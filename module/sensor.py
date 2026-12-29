"""Pure scalar sensor core: C2V readout with optional readout noise / ADC.

The C2V maps displacement to an analog voltage::

    C_t   = C0 / (1 - x / gap)
    C_b   = C0 / (1 + x / gap)
    V     = ((v_ref - (-v_ref)) / Cf) * (C_t - C_b)

The optional readout-noise injection point is fixed at the **end of the C2V
output** (before any ADC / controller).  In the baseline both the readout
noise and the ADC are disabled / passed through.  The readout chain never
modifies the true displacement.
"""
from math import isfinite


def c2v_voltage_value(x: float, C0: float, gap: float, Cf: float, v_ref: float) -> float:
    """Validation-free C2V numeric core (Numba-compatible)."""
    u = x / gap
    C_t = C0 / (1 - u)
    C_b = C0 / (1 + u)
    k_cv = (v_ref - (-v_ref)) / Cf
    return k_cv * (C_t - C_b)


def c2v_voltage(x: float, C0: float, gap: float, Cf: float, v_ref: float) -> float:
    """C2V output voltage (V) for displacement ``x`` (m).  Zero at ``x == 0``."""
    for name, value in (("x", x), ("C0", C0), ("gap", gap), ("Cf", Cf), ("v_ref", v_ref)):
        if not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    if C0 <= 0:
        raise ValueError(f"C0 must be positive, got {C0!r}")
    if gap <= 0:
        raise ValueError(f"gap must be positive, got {gap!r}")
    if Cf <= 0:
        raise ValueError(f"Cf must be positive, got {Cf!r}")
    if abs(x) >= gap:
        raise ValueError(f"|x| must be < gap to keep the parallel-plate model finite, got x={x!r}, gap={gap!r}")

    return c2v_voltage_value(x, C0, gap, Cf, v_ref)


class PassThroughADC:
    """Default ADC adapter: identity (no quantization)."""

    def quantize(self, voltage: float) -> float:
        return voltage

    def __call__(self, voltage: float) -> float:
        return self.quantize(voltage)


class ReadoutChain:
    """C2V core followed by optional readout noise and optional ADC.

    Args:
        C0, gap, Cf, v_ref: C2V parameters.
        readout_noise: ``None`` (baseline, disabled) or an object providing
            ``next()`` (e.g. :class:`module.noise.Noise`) sampled at the
            sensor rate.  Its sample is added at the C2V output.
        adc: ``None`` (baseline, pass-through) or an object providing
            ``quantize(voltage)`` / callable.
    """

    def __init__(self, C0: float, gap: float, Cf: float, v_ref: float, readout_noise=None, adc=None):
        for name, value in (("C0", C0), ("gap", gap), ("Cf", Cf), ("v_ref", v_ref)):
            if not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if C0 <= 0 or gap <= 0 or Cf <= 0:
            raise ValueError("C0, gap and Cf must be positive")
        self.C0 = C0
        self.gap = gap
        self.Cf = Cf
        self.v_ref = v_ref
        self.readout_noise = readout_noise
        self.adc = adc if adc is not None else PassThroughADC()
        self.readout_noise_enabled = readout_noise is not None

    def measure(self, x: float) -> float:
        """Return the measured value: C2V analog voltage + readout noise -> ADC."""
        voltage = c2v_voltage(x, self.C0, self.gap, self.Cf, self.v_ref)
        if self.readout_noise is not None:
            if hasattr(self.readout_noise, "next"):
                voltage = voltage + float(self.readout_noise.next())
            else:
                voltage = voltage + float(self.readout_noise())
        if hasattr(self.adc, "quantize"):
            return float(self.adc.quantize(voltage))
        return float(self.adc(voltage))
