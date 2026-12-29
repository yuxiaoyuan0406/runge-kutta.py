"""Frozen V1.3 Python/SimPy closed-loop reference launcher.

Example (run from the repository root)::

    python examples/closed_loop/main.py \
        --config examples/closed_loop/configs/xiong-2018-baseline.json \
        --duration 0.002 --no-noise --diagnostics 1 \
        --out data/closed_loop_reference/short_deterministic --save
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import simpy

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _parse_args():
    here = os.path.dirname(__file__)
    parser = argparse.ArgumentParser(description="MEMS closed-loop Python/SimPy reference")
    parser.add_argument(
        "--config",
        default=os.path.join(here, "configs", "xiong-2018-baseline.json"),
        help="closed-loop config JSON (default: frozen xiong-2018 baseline)",
    )
    parser.add_argument("--duration", type=float, default=None, help="override runtime [s]")
    parser.add_argument("--no-noise", action="store_true", help="disable thermal noise (A=0)")
    parser.add_argument("--diagnostics", action="store_true", help="enable diagnostic channels")
    parser.add_argument("--out", type=str, default=None, help="output directory (saves result)")
    parser.add_argument("--save", action="store_true", help="save result.npz + summary/config JSON")
    return parser.parse_args()


def main():
    args = _parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    if args.duration is not None:
        config["runtime"] = float(args.duration)
    if args.no_noise:
        config["thermal_noise_asd"] = 0.0
        config["readout_noise_asd"] = 0.0

    env = simpy.Environment()
    system = module.System(env, config, diagnostics=args.diagnostics)
    t0 = time.perf_counter()
    env.run()
    wall = time.perf_counter() - t0

    res = system.result
    meta = res.metadata
    summary = {
        "backend": meta.get("backend"),
        "config": args.config,
        "runtime_s": meta.get("runtime"),
        "N_total": int(res.x.shape[0]),
        "n_ticks": int(res.pid_cmd.shape[0]),
        "x_shape": list(res.x.shape),
        "pid_cmd_shape": list(res.pid_cmd.shape),
        "v_meas_shape": list(res.v_meas.shape),
        "tick_index_shape": list(res.tick_index.shape),
        "first_tick_index": res.tick_index[:5].tolist(),
        "first_pid_cmd": res.pid_cmd[:5].tolist(),
        "first_v_meas": res.v_meas[:5].tolist(),
        "final_state": res.final_state.tolist(),
        "x_min": float(res.x.min()) if res.x.size else None,
        "x_max": float(res.x.max()) if res.x.size else None,
        "finite": bool(np.all(np.isfinite(res.x))),
        "diagnostics_enabled": bool(meta.get("diagnostics_enabled")),
        "diagnostic_shapes": {
            name: list(getattr(res, name).shape)
            for name in ("v", "elec_force", "feedback_accel", "thermal_noise", "enabled")
            if getattr(res, name) is not None
        },
        "R_pid": meta.get("R_pid"),
        "R_sense": meta.get("R_sense"),
        "R_fb": meta.get("R_fb"),
        "N_on": meta.get("N_on"),
        "duty_cycle": meta.get("duty_cycle"),
        "thermal_noise_asd": meta.get("thermal_noise_asd"),
        "noise_seed": meta.get("noise_seed"),
        "readout_noise_enabled": meta.get("readout_noise_enabled"),
        "adc": meta.get("adc"),
        "wall_time_sec": wall,
        "peak_rss_kb": meta.get("peak_rss_kb"),
        "python": meta.get("python"),
        "numpy": meta.get("numpy"),
        "simpy": meta.get("simpy"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.save or args.out is not None:
        out_dir = args.out or os.path.join(
            "data", "closed_loop_reference", time.strftime("%Y%m%d-%H%M%S")
        )
        os.makedirs(out_dir, exist_ok=True)
        arrays = {
            "x": res.x,
            "pid_cmd": res.pid_cmd,
            "v_meas": res.v_meas,
            "tick_index": res.tick_index,
            "final_state": res.final_state,
        }
        for name in ("v", "elec_force", "feedback_accel", "thermal_noise", "enabled"):
            value = getattr(res, name)
            if value is not None:
                arrays[name] = value
        np.savez_compressed(os.path.join(out_dir, "result.npz"), **arrays)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print("saved to", out_dir)


if __name__ == "__main__":
    main()
