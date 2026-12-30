"""5a: extended 10.24 s pure-scalar vs Numba statistical comparison.

Runs the frozen baseline closed loop at 4.096 MHz for T = 10.24 s
(N = 41,943,040) with the same explicit PCG64 noise sample block in both
backends, then compares x/pid_cmd statistics, full-record pointwise differences
and Welch ASD band averages (Hann, nfft = round(1.024*fs), non-overlapping).
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
from scipy.signal import welch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _asd(signal, fs, nfft):
    freqs, pxx = welch(
        signal, fs=fs, window="hann", nperseg=nfft, noverlap=0,
        detrend="constant", scaling="density", return_onesided=True,
    )
    return freqs, np.sqrt(pxx)


def _stats(x):
    return {
        "std_m": float(np.std(x)),
        "rms_m": float(np.sqrt(np.mean(x ** 2))),
        "abs_max_m": float(np.max(np.abs(x))),
        "finite": bool(np.all(np.isfinite(x))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="examples/closed_loop/configs/xiong-2018-baseline.json",
    )
    parser.add_argument("--duration", type=float, default=10.24)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["runtime"] = float(args.duration)
    dt = cfg["mechanic_dt"]
    fs = 1.0 / dt
    n_total = int(round(cfg["runtime"] / dt))
    nfft = int(round(1.024 * fs))
    A = float(cfg["thermal_noise_asd"])
    seed = int(cfg["noise_seed"])

    noise = module.Noise(A, dt, 0.0, seed=seed)
    samples = noise.fill_normal_chunk(n_total)

    report = {
        "config": args.config,
        "runtime_s": cfg["runtime"],
        "N_total": n_total,
        "fs_mech": fs,
        "nfft": nfft,
        "segments": n_total // nfft,
        "window": "hann",
        "noverlap": 0,
        "detrend": "constant",
        "thermal_noise_asd": A,
        "noise_seed": seed,
    }

    t0 = time.perf_counter()
    scalar = module.run_scalar(cfg, thermal_noise_samples=samples)
    scalar_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    numba_res = module.run_numba(cfg, thermal_noise_samples=samples)
    numba_wall = time.perf_counter() - t1

    xs, xn = scalar.x, numba_res.x
    ps, pn = scalar.pid_cmd, numba_res.pid_cmd
    report["scalar"] = {
        "wall_time_sec": scalar_wall,
        "metadata_wall_time_sec": scalar.metadata["wall_time_sec"],
        "peak_rss_kb": scalar.metadata["peak_rss_kb"],
        "x": _stats(xs),
        "pid_cmd_std": float(np.std(ps)),
        "pid_cmd_abs_max": float(np.max(np.abs(ps))),
        "n_ticks": int(ps.shape[0]),
    }
    report["numba"] = {
        "kernel_time_sec": numba_res.metadata["kernel_time_sec"],
        "total_wall_time_sec": numba_res.metadata["total_wall_time_sec"],
        "peak_rss_kb": numba_res.metadata["peak_rss_kb"],
        "x": _stats(xn),
        "pid_cmd_std": float(np.std(pn)),
        "pid_cmd_abs_max": float(np.max(np.abs(pn))),
        "n_ticks": int(pn.shape[0]),
    }

    # Full-record pointwise comparison.
    diff_x = np.abs(xn - xs)
    diff_p = np.abs(pn - ps)
    scale_x = float(max(np.max(np.abs(xs)), np.max(np.abs(xn))))
    scale_p = float(max(np.max(np.abs(ps)), np.max(np.abs(pn))))
    report["pointwise"] = {
        "x_max_abs_diff_m": float(np.max(diff_x)),
        "x_max_normalized_diff": float(np.max(diff_x) / scale_x) if scale_x > 0 else 0.0,
        "pid_cmd_max_abs_diff": float(np.max(diff_p)),
        "pid_cmd_max_normalized_diff": float(np.max(diff_p) / scale_p) if scale_p > 0 else 0.0,
        "tick_index_identical": bool(np.array_equal(scalar.tick_index, numba_res.tick_index)),
    }

    bands = [(10.0, 100.0), (120.0, 130.0), (913.0, 953.0), (10e3, 100e3)]
    f_s, asd_s = _asd(xs, fs, nfft)
    f_n, asd_n = _asd(xn, fs, nfft)
    band_rows = {}
    for f1, f2 in bands:
        mask = (f_s >= f1) & (f_s <= f2)
        sim = np.mean(asd_s[mask])
        num = np.mean(asd_n[mask])
        band_rows[f"{f1:g}_{f2:g}Hz"] = {
            "band_hz": [f1, f2],
            "bins": int(np.count_nonzero(mask)),
            "scalar_mean_asd_pm": float(sim * 1e12),
            "numba_mean_asd_pm": float(num * 1e12),
            "numba_over_scalar_mean_asd": float(num / sim) if sim != 0 else None,
        }
    report["x_asd_bands_pm_per_sqrt_hz"] = band_rows

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)
    print(json.dumps({
        "N_total": n_total,
        "n_ticks": report["scalar"]["n_ticks"],
        "scalar_wall_sec": scalar_wall,
        "numba_kernel_sec": report["numba"]["kernel_time_sec"],
        "pointwise": report["pointwise"],
        "x_asd_bands": band_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
