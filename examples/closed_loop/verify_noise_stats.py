"""P3 statistical validation (frozen one-sided ASD, T = 10.24 s).

Two Numba runs at 4.096 MHz, T = 10.24 s (N = 41,943,040), explicit PCG64
noise block (A = 1 ug/sqrt(Hz), seed = 9784):

1. Open loop (no feedback / no PID, zero external sine): validates the input
   noise ASD against A and the displacement ASD against the frozen plant
   transfer H_xa(f) = m / ((k - m*(2*pi*f)^2) + j*b*(2*pi*f)), including the
   input-referred acceleration ASD.
2. Closed loop (frozen baseline flags, 125 Hz / 1 g sine + thermal noise):
   records output RMS/ASD statistics and finite/stable state; pointwise
   equivalence with the Python references is covered by compare_numba.py.

Welch: scipy.signal.welch, Hann window, non-overlapping segments of
nfft = round(1.024 * fs_mech) = 4,194,304 samples (10 segments),
detrend='constant', scaling='density'; ASD = sqrt(Pxx).
"""
import argparse
import gc
import json
import os
import sys

import numpy as np
from scipy.signal import welch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _welch_asd(signal, fs, nfft):
    freqs, pxx = welch(
        signal,
        fs=fs,
        window="hann",
        nperseg=nfft,
        noverlap=0,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    return freqs, np.sqrt(pxx)


def _band_metrics(freqs, asd, theory, band):
    f1, f2 = band
    mask = (freqs >= f1) & (freqs <= f2)
    if not np.any(mask):
        return None
    sim = asd[mask]
    th = theory[mask]
    ratio = sim / th
    return {
        "band_hz": [f1, f2],
        "n_bins": int(np.count_nonzero(mask)),
        "sim_mean_asd": float(np.mean(sim)),
        "theory_mean_asd": float(np.mean(th)),
        "ratio_mean_asd": float(np.mean(sim) / np.mean(th)),
        "ratio_rms_asd": float(np.sqrt(np.mean(sim ** 2)) / np.sqrt(np.mean(th ** 2))),
        "ratio_std": float(np.std(ratio)),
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
        base = json.load(f)
    runtime = float(args.duration)
    cfg = dict(base)
    cfg["runtime"] = runtime
    dt = cfg["mechanic_dt"]
    fs = 1.0 / dt
    n_total = int(round(runtime / dt))
    nfft = int(round(1.024 * fs))
    A = float(cfg["thermal_noise_asd"])
    seed = int(cfg["noise_seed"])
    m = float(cfg["mass"])
    k = float(cfg["spring_coef"])
    b = float(cfg["damping_coef"])

    report = {
        "config": args.config,
        "runtime_s": runtime,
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

    # Explicit PCG64 noise block shared by both cases.
    noise = module.Noise(A, dt, 0.0, seed=seed)
    samples = noise.fill_normal_chunk(n_total)
    theory_std = A / np.sqrt(2.0 * dt)
    report["noise_block"] = {
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples)),
        "theory_std": float(theory_std),
        "std_ratio": float(np.std(samples) / theory_std),
    }

    # 1) Open loop: no feedback, no PID, no external sine.
    cfg_open = dict(cfg)
    cfg_open["enable_feedback"] = False
    cfg_open["enable_pid"] = False
    cfg_open["extern_accel_amp"] = 0.0
    res_open = module.run_numba(cfg_open, thermal_noise_samples=samples)
    x_open = res_open.x
    report["open_loop"] = {
        "kernel_time_sec": res_open.metadata["kernel_time_sec"],
        "peak_rss_kb": res_open.metadata["peak_rss_kb"],
        "finite": bool(np.all(np.isfinite(x_open))),
        "x_std_m": float(np.std(x_open)),
        "x_rms_m": float(np.sqrt(np.mean(x_open ** 2))),
        "x_abs_max_m": float(np.max(np.abs(x_open))),
        "theory_x_rms_m": None,  # filled after ASD integration if needed
    }
    f_n, asd_n = _welch_asd(samples, fs, nfft)
    mask_hi = (f_n >= 10e3) & (f_n <= 300e3) & (f_n < fs / 2.0)
    report["input_noise_asd"] = {
        "band_hz": [10e3, 300e3],
        "sim_mean_asd": float(np.mean(asd_n[mask_hi])),
        "ratio_to_A": float(np.mean(asd_n[mask_hi]) / A),
        "bins": int(np.count_nonzero(mask_hi)),
    }
    f_x, asd_x = _welch_asd(x_open, fs, nfft)
    omega = 2.0 * np.pi * f_x
    H = m / ((k - m * omega ** 2) + 1j * b * omega)
    theory_x = np.abs(H) * A  # m/sqrt(Hz) for white acceleration ASD A
    report["open_loop"]["displacement_asd_bands"] = {
        "10_100Hz": _band_metrics(f_x, asd_x, theory_x, (10.0, 100.0)),
        "120_130Hz": _band_metrics(f_x, asd_x, theory_x, (120.0, 130.0)),
        "913_953Hz": _band_metrics(f_x, asd_x, theory_x, (913.0, 953.0)),
    }
    # Units: report pm/sqrt(Hz) for readability.
    for name, item in list(report["open_loop"]["displacement_asd_bands"].items()):
        if item is not None:
            item["sim_mean_asd_pm"] = item.pop("sim_mean_asd") * 1e12
            item["theory_mean_asd_pm"] = item.pop("theory_mean_asd") * 1e12
    peak_idx = int(np.argmax(theory_x))
    report["open_loop"]["theory_resonance_peak"] = {
        "freq_hz": float(f_x[peak_idx]),
        "asd_pm_per_sqrt_hz": float(theory_x[peak_idx] * 1e12),
    }
    # Input-referred acceleration ASD: ASD_x(f)/|H_xa(f)| in high bands.
    input_ref = {}
    for f1, f2 in ((10e3, 100e3), (10e3, 300e3)):
        mask = (f_x >= f1) & (f_x <= f2) & (f_x < fs / 2.0)
        ratio = asd_x[mask] / np.abs(H[mask])
        input_ref[f"{int(f1/1e3)}_{int(f2/1e3)}kHz"] = {
            "band_hz": [f1, f2],
            "bins": int(np.count_nonzero(mask)),
            "mean_input_asd": float(np.mean(ratio)),
            "median_input_asd": float(np.median(ratio)),
            "ratio_mean_to_A": float(np.mean(ratio) / A),
            "ratio_median_to_A": float(np.median(ratio) / A),
            "std_to_A": float(np.std(ratio) / A),
        }
    report["open_loop"]["input_referred_accel_asd"] = input_ref
    del x_open, asd_n, asd_x, f_n, f_x
    gc.collect()

    # 2) Closed loop baseline (signal + thermal noise).
    res_cl = module.run_numba(cfg, thermal_noise_samples=samples)
    x_cl = res_cl.x
    pid_cl = res_cl.pid_cmd
    report["closed_loop"] = {
        "kernel_time_sec": res_cl.metadata["kernel_time_sec"],
        "peak_rss_kb": res_cl.metadata["peak_rss_kb"],
        "finite": bool(np.all(np.isfinite(x_cl))),
        "x_std_m": float(np.std(x_cl)),
        "x_rms_m": float(np.sqrt(np.mean(x_cl ** 2))),
        "x_abs_max_m": float(np.max(np.abs(x_cl))),
        "final_state": res_cl.final_state.tolist(),
        "pid_cmd_std": float(np.std(pid_cl)),
        "pid_cmd_abs_max": float(np.max(np.abs(pid_cl))),
        "n_ticks": int(pid_cl.shape[0]),
    }
    f_cl, asd_cl = _welch_asd(x_cl, fs, nfft)
    cl_bands = {}
    for f1, f2 in ((10.0, 100.0), (120.0, 130.0), (913.0, 953.0), (10e3, 100e3)):
        mask = (f_cl >= f1) & (f_cl <= f2)
        if np.any(mask):
            cl_bands[f"{f1:g}_{f2:g}Hz"] = {
                "band_hz": [f1, f2],
                "bins": int(np.count_nonzero(mask)),
                "mean_asd_pm": float(np.mean(asd_cl[mask]) * 1e12),
                "rms_asd_pm": float(np.sqrt(np.mean(asd_cl[mask] ** 2)) * 1e12),
            }
    report["closed_loop"]["x_asd_bands_pm_per_sqrt_hz"] = cl_bands

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)
    print(json.dumps({
        "noise_block": report["noise_block"],
        "input_noise_asd": report["input_noise_asd"],
        "open_loop_bands": {
            k: {kk: vv for kk, vv in v.items() if kk in ("ratio_mean_asd", "ratio_rms_asd")}
            for k, v in report["open_loop"]["displacement_asd_bands"].items() if v
        },
        "open_loop_input_referred": input_ref,
        "closed_loop": {
            "kernel_time_sec": report["closed_loop"]["kernel_time_sec"],
            "peak_rss_kb": report["closed_loop"]["peak_rss_kb"],
            "finite": report["closed_loop"]["finite"],
            "x_rms_m": report["closed_loop"]["x_rms_m"],
            "x_abs_max_m": report["closed_loop"]["x_abs_max_m"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
