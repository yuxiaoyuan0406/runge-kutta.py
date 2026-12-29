"""P3 128 MHz functional test (no thermal runtime target).

Frozen V1.3 + confirmed D-01: fs_mech = 128 MHz, T = 1.024 s,
N = 131,072,000 mechanical steps, PID/feedback still 128 kHz
(R_pid = R_fb = 1000, N_on = 500, second half enabled).
Runs zero-noise deterministic and noisy (same frozen input: 125 Hz / 1 g
sine + 1 ug/sqrt(Hz) thermal noise) cases in one process, releasing arrays
between cases.  Summary JSON only (full x is 1000 MiB and not saved).
"""
import argparse
import gc
import json
import os
import platform
import sys
import time

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _meminfo():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:") or line.startswith("MemAvailable:"):
                    print(line.strip())
    except Exception:
        pass


def _summarize(res):
    meta = res.metadata
    return {
        "kernel_time_sec": float(meta["kernel_time_sec"]),
        "noise_generation_sec": float(meta["noise_generation_sec"]),
        "total_wall_time_sec": float(meta["total_wall_time_sec"]),
        "peak_rss_kb": meta["peak_rss_kb"],
        "N_total": int(meta["N_total"]),
        "n_ticks": int(meta["n_ticks"]),
        "x_shape": list(res.x.shape),
        "x_bytes": int(res.x.nbytes),
        "pid_cmd_shape": list(res.pid_cmd.shape),
        "tick_index_shape": list(res.tick_index.shape),
        "tick_index_head": res.tick_index[:5].tolist(),
        "R_pid": meta["R_pid"],
        "R_sense": meta["R_sense"],
        "R_fb": meta["R_fb"],
        "N_on": meta["N_on"],
        "finite": bool(np.all(np.isfinite(res.x))),
        "x_abs_max": float(np.max(np.abs(res.x))),
        "x_min": float(np.min(res.x)),
        "x_max": float(np.max(res.x)),
        "final_state": res.final_state.tolist(),
        "first_pid_cmd": res.pid_cmd[:3].tolist(),
        "first_v_meas": res.v_meas[:3].tolist(),
        "diagnostics_enabled": bool(meta["diagnostics_enabled"]),
        "thermal_noise_asd": meta["thermal_noise_asd"],
        "noise_seed": meta["noise_seed"],
        "noise_block": meta.get("noise_block"),
        "numba_version": meta.get("numba_version"),
        "python": meta.get("python"),
        "numpy": meta.get("numpy"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="examples/closed_loop/configs/xiong-2018-baseline.json",
    )
    parser.add_argument("--duration", type=float, default=1.024)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base = json.load(f)
    dt = 1.0 / 128e6
    base["mechanic_dt"] = dt
    base["runtime"] = float(args.duration)
    base["samp_rate"] = 128000.0
    base["fs_pid"] = 128000.0
    base["fs_sense"] = 128000.0
    base["fs_feedback"] = 128000.0

    report = {
        "case": "128MHz functional",
        "config": args.config,
        "mechanic_dt": dt,
        "runtime_s": base["runtime"],
        "expected_N_total": int(round(base["runtime"] / dt)),
        "expected_n_ticks": int(round(base["runtime"] * 128000.0)),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
    }
    _meminfo()

    # Compile on a tiny config sharing the same dtype signature.
    tiny = dict(base)
    tiny["runtime"] = 2 * dt
    tiny["thermal_noise_asd"] = 0.0
    t0 = time.perf_counter()
    tiny_res = module.run_numba(tiny)
    report["jit_first_call_sec"] = time.perf_counter() - t0
    del tiny_res
    gc.collect()

    # Deterministic zero noise.
    det = dict(base)
    det["thermal_noise_asd"] = 0.0
    det["readout_noise_asd"] = 0.0
    res = module.run_numba(det)
    report["deterministic"] = _summarize(res)
    del res
    gc.collect()

    # Noisy functional validation (same frozen input).
    noisy = dict(base)
    noisy["thermal_noise_asd"] = float(base.get("thermal_noise_asd", 9.80665e-6))
    res = module.run_numba(noisy)
    report["noisy"] = _summarize(res)
    del res
    gc.collect()

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)
    print(json.dumps({
        "jit_first_call_sec": report["jit_first_call_sec"],
        "deterministic": {k: report["deterministic"][k] for k in (
            "kernel_time_sec", "peak_rss_kb", "N_total", "n_ticks", "finite",
            "x_abs_max", "final_state")},
        "noisy": {k: report["noisy"][k] for k in (
            "kernel_time_sec", "noise_generation_sec", "peak_rss_kb",
            "N_total", "n_ticks", "finite", "x_abs_max", "final_state")},
    }, indent=2))


if __name__ == "__main__":
    main()
