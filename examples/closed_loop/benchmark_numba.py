"""P3 performance/memory benchmark for the Numba backend.

Reports JIT first-call time (tiny warmup run), then target runs with kernel
time, noise-generation time, total wall time, peak RSS and output sizes.
Run with ``--skip-warmup`` in a fresh process to measure a cold target run
(first call includes JIT).
"""
import argparse
import gc
import json
import os
import resource
import sys
import platform

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _meminfo():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return line.strip()
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="examples/closed_loop/configs/xiong-2018-baseline.json",
    )
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.duration is not None:
        cfg["runtime"] = float(args.duration)

    report = {
        "config": args.config,
        "runtime_s": cfg["runtime"],
        "mechanic_dt": cfg["mechanic_dt"],
        "thermal_noise_asd": cfg.get("thermal_noise_asd"),
        "noise_seed": cfg.get("noise_seed"),
        "skip_warmup": bool(args.skip_warmup),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "meminfo": _meminfo(),
        "jit_first_call_sec": None,
        "runs": [],
    }

    if not args.skip_warmup:
        report["jit_first_call_sec"] = float(module.warmup_numba())

    for i in range(args.repeat):
        res = module.run_numba(cfg)
        meta = res.metadata
        row = {
            "index": i,
            "kernel_time_sec": float(meta["kernel_time_sec"]),
            "noise_generation_sec": float(meta["noise_generation_sec"]),
            "total_wall_time_sec": float(meta["total_wall_time_sec"]),
            "peak_rss_kb": meta["peak_rss_kb"],
            "N_total": int(meta["N_total"]),
            "n_ticks": int(meta["n_ticks"]),
            "x_shape": list(res.x.shape),
            "pid_cmd_shape": list(res.pid_cmd.shape),
            "v_meas_shape": list(res.v_meas.shape),
            "tick_index_shape": list(res.tick_index.shape),
            "x_bytes": int(res.x.nbytes),
            "finite": bool(np.all(np.isfinite(res.x))),
            "x_abs_max": float(np.max(np.abs(res.x))),
            "final_state": res.final_state.tolist(),
            "first_tick_index": res.tick_index[:5].tolist(),
            "diagnostics_enabled": bool(meta["diagnostics_enabled"]),
            "noise_block": meta.get("noise_block"),
            "numba_version": meta.get("numba_version"),
            "R_pid": meta.get("R_pid"),
            "R_fb": meta.get("R_fb"),
            "N_on": meta.get("N_on"),
        }
        report["runs"].append(row)
        del res
        gc.collect()
        print(json.dumps(row))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
