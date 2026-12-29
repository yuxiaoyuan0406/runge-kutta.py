from .spring_damping import SpringDampingSystem
from .pid import PID
from .elec_feedback import ElecFeedback
from .elec_feedback import C2V
from .system import System, SystemState, SystemResult, external_force
from .model import ClosedLoopModel, run_scalar
from . import diagnostics
from .diagnostics import get_diag_save, set_diag_save


def run_numba(*args, **kwargs):
    """Lazy entry to the optional Numba backend (raises ImportError if missing)."""
    from .numba_backend import run_numba as _run_numba
    return _run_numba(*args, **kwargs)


def warmup_numba():
    """Lazy entry to the Numba JIT warmup helper."""
    from .numba_backend import warmup_numba as _warmup
    return _warmup()
from .noise import Noise
from .base import ModuleBase
from .plant import rk4_step, plant_deriv, validate_plant_params
from .sensor import c2v_voltage, ReadoutChain, PassThroughADC
from .controller import PIDController, pid_tick
from .actuator import electrostatic_force, feedback_enabled, enabled_steps
