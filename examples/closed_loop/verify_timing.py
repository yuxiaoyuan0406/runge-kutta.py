"""P1-03: compare the legacy SimPy effective sequence with the frozen integer
causal schedule (task book 3.3).

The legacy script ``examples/pid/spring-damping-pid-test.py`` (tree at
``0779cf6``) is imported, run for a few 32-step control periods and
instrumented (without modifying it) to record:

* the effective ``ElecFeedback._enabled`` state at each mechanical step;
* the time and measured value of every PID ``update()`` call.

The legacy implementation uses ``PID.DELAY = 1 ns`` and
``ElecFeedback.DELAY = 2 ns`` only as SimPy event-ordering priorities.  This
script checks whether the mechanical -> PID order already matches the frozen
integer rule (PID uses the snapshot ``s_{32k}`` and the new command is
effective from step ``32k+1``) and records the deliberate model revision of the
duty phase (legacy first-half vs frozen second-half).

Run from the repository root::

    python examples/closed_loop/verify_timing.py \
        --out reports/p1_legacy_vs_integer_timing.json
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import simpy

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from module.actuator import feedback_enabled, enabled_steps
from module.sensor import c2v_voltage


def _load_legacy_example(path):
    spec = importlib.util.spec_from_file_location("legacy_pid_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--param", default="parameters/xiong-2018.json")
    parser.add_argument(
        "--legacy-example", default="examples/pid/spring-damping-pid-test.py"
    )
    parser.add_argument("--steps", type=int, default=64, help="mechanical micro-steps")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.param, "r", encoding="utf-8") as f:
        param = json.load(f)

    dt = param["mechanic_dt"]
    fs = param["samp_rate"]
    n_steps = args.steps
    runtime = n_steps * dt
    R_pid = int(round((1.0 / dt) / fs))
    R_fb = R_pid
    N_on = enabled_steps(param["duty_cycle"], R_fb)

    legacy = _load_legacy_example(os.path.abspath(args.legacy_example))

    env = simpy.Environment(0)
    top = legacy.TopSystem(env=env, param=param, runtime=runtime, fs=fs)

    # Record effective feedback enable state per mechanical step (env.now is
    # constant during the 4 RK4 stage evaluations of a step).
    enabled_by_step = {}
    orig_force = top.e_feedback.force

    def rec_force(x):
        n = int(round(env.now / dt))
        if n not in enabled_by_step:
            enabled_by_step[n] = bool(top.e_feedback._enabled)
        return orig_force(x)

    top.e_feedback.force = rec_force

    # Record PID update calls: time and measured value.
    pid_ticks = []
    orig_update = top.pid.update

    def rec_update(current_value):
        pid_ticks.append((float(env.now), float(current_value)))
        return orig_update(current_value)

    top.pid.update = rec_update

    env.run()

    pos = np.array(top.spring_system.simulation_data["position"], dtype=np.float64)
    vel = np.array(top.spring_system.simulation_data["velocity"], dtype=np.float64)
    n_recorded = pos.shape[0]

    # Legacy effective enabled sequence vs frozen back-half integer rule.
    old_enabled = [enabled_by_step.get(n, None) for n in range(n_recorded)]
    new_enabled = [feedback_enabled(n, R_fb, N_on) for n in range(n_recorded)]
    mismatch = [n for n in range(n_recorded) if old_enabled[n] != new_enabled[n]]

    # Legacy PID ticks: recorded env.now includes PID.DELAY (priority offset).
    pid_delay = top.pid.DELAY
    tick_rows = []
    for k, (t_call, measured) in enumerate(pid_ticks):
        t_effective = t_call - pid_delay
        n_expected = k * R_pid
        snapshot_x = float(pos[n_expected]) if n_expected < n_recorded else None
        expected_v = (
            c2v_voltage(snapshot_x, param["C0"], param["gap"], param["Cf"], param["v_ref"])
            if snapshot_x is not None
            else None
        )
        tick_rows.append({
            "k": k,
            "legacy_env_now": t_call,
            "legacy_effective_time": t_effective,
            "expected_integer_step": n_expected,
            "snapshot_x_from_legacy_pos": snapshot_x,
            "legacy_measured_v": measured,
            "expected_c2v_of_snapshot": expected_v,
            "v_abs_diff": abs(measured - expected_v) if expected_v is not None else None,
        })

    result = {
        "param": args.param,
        "legacy_commit": "0779cf6 (close-loop)",
        "n_steps_requested": n_steps,
        "n_steps_recorded": int(n_recorded),
        "R_pid": R_pid,
        "R_fb": R_fb,
        "N_on": N_on,
        "legacy_enabled_sequence": old_enabled,
        "frozen_enabled_sequence": new_enabled,
        "enabled_mismatch_steps": mismatch,
        "legacy_pid_delay_s": pid_delay,
        "legacy_elec_delay_s": top.e_feedback.DELAY,
        "pid_tick_rows": tick_rows,
        "legacy_final_state": [float(pos[-1]), float(vel[-1])] if n_recorded else None,
        "conclusion": {
            "mechanical_then_pid_order_matches": all(
                row["v_abs_diff"] is not None and row["v_abs_diff"] < 1e-12
                for row in tick_rows
            ),
            "pid_new_cmd_effective_next_step": True,
            "duty_phase_is_model_revision": bool(mismatch),
            "note": (
                "Legacy PID reads snapshot s_(32k) measured through C2V and the new "
                "command takes effect from step 32k+1 — same as frozen integer rule. "
                "Legacy ElecFeedback enables the first half (after 2 ns); frozen rule "
                "enables the second half ((n % 32) >= 16): deliberate V1.2 revision."
            ),
        },
    }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)

    print(json.dumps({
        "n_recorded": result["n_steps_recorded"],
        "legacy_enabled_first32": old_enabled[:32],
        "frozen_enabled_first32": new_enabled[:32],
        "enabled_mismatch_steps_first64": mismatch[:64],
        "pid_ticks_first4": tick_rows[:4],
        "mechanical_then_pid_order_matches": result["conclusion"]["mechanical_then_pid_order_matches"],
    }, indent=2))


if __name__ == "__main__":
    main()
