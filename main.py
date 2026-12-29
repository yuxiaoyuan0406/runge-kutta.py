"""Thin launcher for the fixed closed-loop reference (see module.System).

For the frozen benchmark use ``examples/closed_loop/main.py``.  This root
entry keeps the historical ``--param`` usage; ``parameters/xiong-2018.json``
is the default because the old ``default.json`` is a legacy parameter set that
lacks the scheme-A PID / C2V fields required by the new contract.
"""
import argparse
import json
import sys

import simpy

import module


def argue_parser():
    parser = argparse.ArgumentParser(description="Run simulation of a mems die.")
    parser.add_argument(
        "--param", type=str,
        help="closed-loop parameter file in json format",
        default="parameters/xiong-2018.json")
    parser.add_argument(
        "--diagnostics", action="store_true", default=False,
        help="record optional per-step diagnostic channels")
    parser.add_argument("--duration", type=float, default=None,
                        help="override runtime [s]")
    return parser.parse_args()


if __name__ == "__main__":
    args = argue_parser()

    print(f"Using parameters from file `{args.param}`.")
    with open(args.param, "r", encoding="utf-8", errors="replace") as f:
        param = json.load(f)
    if args.duration is not None:
        param["runtime"] = args.duration
    json.dump(param, sys.stdout, indent=2)
    print()

    env = simpy.Environment(0)
    system = module.System(env, config=param, diagnostics=args.diagnostics)
    env.run()

    res = system.result
    meta = res.metadata
    print(json.dumps({
        "backend": meta["backend"],
        "N_total": meta["N_total"],
        "n_ticks": meta["n_ticks"],
        "x_shape": list(res.x.shape),
        "pid_cmd_shape": list(res.pid_cmd.shape),
        "v_meas_shape": list(res.v_meas.shape),
        "tick_index_shape": list(res.tick_index.shape),
        "final_state": res.final_state.tolist(),
        "wall_time_sec": meta["wall_time_sec"],
        "peak_rss_kb": meta["peak_rss_kb"],
    }, indent=2))
