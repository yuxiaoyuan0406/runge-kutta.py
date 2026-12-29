"""Recorder-only global diagnostic save switch (task book 5.6).

This is the only global variable allowed by the architecture.  It controls
whether the optional per-mechanical-step diagnostics (``v``, electrostatic
force, feedback acceleration, thermal noise sample, enabled phase) are
recorded.  It must never influence physics, scheduling or RNG consumption.

The switch is read when a model is constructed; pass ``diagnostics=True/False``
explicitly to override it for one instance.
"""
DIAG_SAVE = False


def set_diag_save(enabled: bool) -> bool:
    """Set the global diagnostic save switch and return the new value."""
    global DIAG_SAVE
    DIAG_SAVE = bool(enabled)
    return DIAG_SAVE


def get_diag_save() -> bool:
    """Return the current global diagnostic save switch."""
    return bool(DIAG_SAVE)
