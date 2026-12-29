"""P3: compare pure scalar reference vs Numba backend on identical inputs."""
import argparse
import json
import os
import sys

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _metrics(ref, got, exact=False):
    ref = np.asarray(ref)
    got = np.asarray(got)
    out = {
        "ref_shape": list(ref.shape),
        "got_shape": list(got.shape),
        "shape_equal": ref.shape == got.shape,
    }
    if ref.shape != got.shape:
        return out
    if ref.size == 0:
        out.update({"empty": True, "max_abs_diff": 0.0, "max_normalized_diff": 0.0,
                    "identical": True})
        return out
    if exact or np.issubdtype(ref.dtype, np.integer):
        mismatches = int(np.count_nonzero(ref != got))
        out.update({
            "identical": mismatches == 0,
            "mismatches": mismatches,
            "max_abs_diff": 0.0,
            "max_normalized_diff": 0.0,
        })
        return out
    a = ref.astype(np.float64)
    b = got.astype(np.float64)
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
    max_norm = max_abs / scale if scale > 0 else max_abs
    out.update({
        "identical": max_abs == 0.0,
        "max_abs_diff": max_abs,
        "max_normalized_diff": max_norm,
        "ref_abs_max": scale,
    })
    return out


CHANNELS = (
    "x", "pid_cmd", "v_meas", "tick_index", "final_state",
    "v", "elec_force", "feedback_accel", "thermal_noise", "enabled",
)


def _compare(ref, got):
    channels = {}
    for name in CHANNELS:
        a = getattr(ref, name)
        b = getattr(got, name)
        if a is None and b is None:
            continue
        if a is None or b is None:
            channels[name] = {"one_side_none": True}
            continue
        channels[name] = _metrics(a, b, exact=(name == "tick_index"))
    max_abs = max((v.get("max_abs_diff", 0.0) for v in channels.values()), default=0.0)
    max_norm = max((v.get("max_normalized_diff", 0.0) for v in channels.values()), default=0.0)
    return {
        "channels": channels,
        "all_shapes_equal": all(v.get("shape_equal", False) for v in channels.values()),
        "all_values_identical": all(v.get("identical", False) for v in channels.values()),
        "max_abs_diff_overall": max_abs,
        "max_normalized_diff_overall": max_norm,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="examples/closed_loop/configs/xiong-2018-baseline.json",
    )
    parser.add_argument("--duration", type=float, default=0.002)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base = json.load(f)
    base["runtime"] = float(args.duration)

    report = {"config": args.config, "duration_s": args.duration, "checks": {}}

    # Deterministic zero noise.
    cfg_det = dict(base)
    cfg_det["thermal_noise_asd"] = 0.0
    cfg_det["readout_noise_asd"] = 0.0
    ref = module.run_scalar(cfg_det, diagnostics=True)
    got = module.run_numba(cfg_det, diagnostics=True)
    check = _compare(ref, got)
    check["N_total"] = int(ref.x.shape[0])
    check["n_ticks"] = int(ref.pid_cmd.shape[0])
    report["checks"]["deterministic_scalar_vs_numba"] = check

    # Same explicit PCG64 noise samples.
    cfg_noise = dict(base)
    dt = cfg_noise["mechanic_dt"]
    n_total = int(round(cfg_noise["runtime"] / dt))
    if cfg_noise.get("thermal_noise_asd", 0.0) > 0:
        noise = module.Noise(
            cfg_noise["thermal_noise_asd"], dt,
            cfg_noise.get("thermal_noise_mean", 0.0),
            seed=cfg_noise.get("noise_seed", 9784),
        )
        samples = noise.fill_normal_chunk(n_total)
        ref_n = module.run_scalar(cfg_noise, thermal_noise_samples=samples, diagnostics=True)
        got_n = module.run_numba(cfg_noise, thermal_noise_samples=samples, diagnostics=True)
        check = _compare(ref_n, got_n)
        check.update({
            "N_total": int(ref_n.x.shape[0]),
            "n_ticks": int(ref_n.pid_cmd.shape[0]),
            "seed": cfg_noise.get("noise_seed", 9784),
            "noise_sample_std": float(np.std(samples)),
            "expected_sample_std": float(cfg_noise["thermal_noise_asd"] / np.sqrt(2.0 * dt)),
        })
        report["checks"]["noisy_same_explicit_samples_scalar_vs_numba"] = check
    else:
        report["checks"]["noisy_same_explicit_samples_scalar_vs_numba"] = {
            "skipped": "thermal_noise_asd <= 0"
        }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)

    summary = {}
    for name, check in report["checks"].items():
        if "skipped" in check:
            summary[name] = check
            continue
        summary[name] = {
            "all_shapes_equal": check["all_shapes_equal"],
            "all_values_identical": check["all_values_identical"],
            "max_abs_diff_overall": check["max_abs_diff_overall"],
            "max_normalized_diff_overall": check["max_normalized_diff_overall"],
            "N_total": check["N_total"],
            "n_ticks": check["n_ticks"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
