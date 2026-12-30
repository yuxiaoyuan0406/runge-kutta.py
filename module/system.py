"""Closed-loop MEMS accelerometer reference models (Python/SimPy + scalar).

The frozen V1.3 stepping logic lives in :class:`module.model.ClosedLoopModel`
and is shared by:

* :class:`System` — the Python + SimPy reference adapter (adds
  ``yield env.timeout(dt)`` after every mechanical micro-step);
* :func:`module.model.run_scalar` — the pure scalar reference runner.

The legacy ``SystemState`` / ``SpringDampingSystem`` / ``module.PID`` /
``ElecFeedback`` classes are kept for old SimPy comparison runs; they are not
used by the frozen reference implementation.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import simpy

from .model import ClosedLoopModel, SystemResult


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


class System:
    """Python/SimPy reference adapter around :class:`ClosedLoopModel`.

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
        diagnostics: Optional[bool] = None,
        adc=None,
        readout_noise=None,
        thermal_noise_samples=None,
        enable_feedback=None,
        enable_pid=None,
        controller=None,
        command_quantizer=None,
    ) -> None:
        self.env = env
        self.model = ClosedLoopModel(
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
            backend_label="python-simpy",
        )
        self.config = self.model.config
        self.result = self.model.result
        self._process = self.env.process(self.run())

    def __getattr__(self, name: str):
        # Delegate read-only convenience attributes (dt, R_pid, ...) to the model.
        model = self.__dict__.get("model")
        if model is not None and hasattr(model, name):
            return getattr(model, name)
        raise AttributeError(name)

    def run(self):
        """SimPy process: one mechanical micro-step per integer step ``n``."""
        model = self.model
        dt = model.dt
        for _ in range(model.N_total):
            model.step()
            yield self.env.timeout(dt)
        self.result = model.finalize()
