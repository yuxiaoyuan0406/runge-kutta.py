"""P2: compare Python/SimPy reference vs pure scalar reference.

Runs both backends on the frozen configuration for a short deterministic
segment and for the same explicit noise-sample segment, and reports per-channel
shape / max-abs / normalized diffs.  Optionally compares the new scalar result
against archived P1 SimPy ``result.npz`` files.

Run from the repository root::

    python examples/closed_loop/compare_reference.py \
        --duration 0.002 \
        --archive-deterministic data/closed_loop_reference/p1_short_deterministic/result.npz \
        --archive-noisy data/closed_loop_reference/p1_short_noisy_seed9784/result.npz \
        --out /tmp/p2_reference_equivalence.json
"""
import argparse
import json
import os
import sys

import numpy as np
import simpy

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import module  # noqa: E402


def _metrics(ref, got, name=None, exact_int=False):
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
        out.update({"empty": True, "max_abs_diff": 0.0, "max_normalized_diff": 0.0})
        return out
    if exact_int or np.issubdtype(ref.dtype, np.integer):
        mismatches = int(np.count_nonzero(ref != got))
        out.update({
            "identical": mismatches == 0,
            "mismatches": mismatches,
            "max_abs_diff": 0.0,
            "max_normalized_diff": 0.0,
        })
        return out
    ref_f = ref.astype(np.float64)
    got_f = got.astype(np.float64)
    diff = np.abs(got_f - ref_f)
    max_abs = float(np.max(diff))
    scale = float(max(np.max(np.abs(ref_f)), np.max(np.abs(got_f))))
    max_norm = max_abs / scale if scale > 0 else max_abs
    out.update({
        "identical": max_abs == 0.0,
        "max_abs_diff": max_abs,
        "max_normalized_diff": max_norm,
        "ref_abs_max": scale,
    })
    return out


def _compare_results(ref, got, channels, exact_channels=()):
    report = {}
    for name in channels:
        a = getattr(ref, name)
        b = getattr(got, name)
        if a is None and b is None:
            continue
        if a is None or b is None:
            report[name] = {"one_side_none": True}
            continue
        report[name] = _metrics(a, b, exact_int=(name in exact_channels))
    shapes_equal = all(v.get("shape_equal", False) for v in report.values())
    max_abs = max((v.get("max_abs_diff", 0.0) for v in report.values()), default=0.0)
    max_norm = max((v.get("max_normalized_diff", 0.0) for v in report.values()), default=0.0)
    all_equal = all(v.get("identical", False) for v in report.values())
    return {
        "channels": report,
        "all_shapes_equal": bool(shapes_equal),
        "all_values_identical": bool(all_equal),
        "max_abs_diff_overall": max_abs,
        "max_normalized_diff_overall": max_norm,
    }


def _run_simpy(cfg, **kwargs):
    env = simpy.Environment()
    system = module.System(env, cfg, **kwargs)
    env.run()
    return system.result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="examples/closed_loop/configs/xiong-2018-baseline.json",
    )
    parser.add_argument("--duration", type=float, default=0.002)
    parser.add_argument("--archive-deterministic", default=None)
    parser.add_argument("--archive-noisy", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base = json.load(f)
    base["runtime"] = float(args.duration)

    channels = (
        "x", "pid_cmd", "v_meas", "tick_index", "final_state",
        "v", "elec_force", "feedback_accel", "thermal_noise", "enabled",
    )
    report = {
        "config": args.config,
        "duration_s": args.duration,
        "checks": {},
    }

    # 1) Deterministic zero noise.
    cfg_det = dict(base)
    cfg_det["thermal_noise_asd"] = 0.0
    cfg_det["readout_noise_asd"] = 0.0
    ref_det = _run_simpy(cfg_det, diagnostics=True)
    got_det = module.run_scalar(cfg_det, diagnostics=True)
    report["checks"]["deterministic_simpy_vs_scalar"] = _compare_results(
        ref_det, got_det, channels, exact_channels=("tick_index",)
    )
    report["checks"]["deterministic_simpy_vs_scalar"]["N_total"] = int(ref_det.x.shape[0])
    report["checks"]["deterministic_simpy_vs_scalar"]["n_ticks"] = int(ref_det.pid_cmd.shape[0])

    # 2) Same explicit noise samples for both backends.
    cfg_noise = dict(base)
    if cfg_noise.get("thermal_noise_asd", 0.0) > 0:
        dt = cfg_noise["mechanic_dt"]
        n_total = int(round(cfg_noise["runtime"] / dt))
        noise = module.Noise(
            cfg_noise["thermal_noise_asd"], dt,
            cfg_noise.get("thermal_noise_mean", 0.0),
            seed=cfg_noise.get("noise_seed", 9784),
        )
        samples = np.array([noise.next() for _ in range(n_total)], dtype=np.float64)
        ref_noise = _run_simpy(
            cfg_noise, thermal_noise_samples=samples, diagnostics=True
        )
        got_noise = module.run_scalar(
            cfg_noise, thermal_noise_samples=samples, diagnostics=True
        )
        report["checks"]["noisy_same_explicit_samples_simpy_vs_scalar"] = _compare_results(
            ref_noise, got_noise, channels, exact_channels=("tick_index",)
        )
        report["checks"]["noisy_same_explicit_samples_simpy_vs_scalar"].update({
            "seed": cfg_noise.get("noise_seed", 9784),
            "N_total": int(ref_noise.x.shape[0]),
            "n_ticks": int(ref_noise.pid_cmd.shape[0]),
            "noise_sample_std": float(np.std(samples)),
            "expected_sample_std": float(
                cfg_noise["thermal_noise_asd"] / np.sqrt(2.0 * dt)
            ),
        })
    else:
        report["checks"]["noisy_same_explicit_samples_simpy_vs_scalar"] = {
            "skipped": "thermal_noise_asd <= 0"
        }

    # 3) Optional comparison against archived P1 SimPy results.
    if args.archive_deterministic:
        archive = dict(np.load(args.archive_deterministic))
        got = module.run_scalar(cfg_det, diagnostics=True)
        report["checks"]["archive_p1_deterministic_vs_scalar"] = _compare_results(
            type("R", (), archive)(), got, channels, exact_channels=("tick_index",)
        )
        report["checks"]["archive_p1_deterministic_vs_scalar"]["archive"] = args.archive_deterministic
    if args.archive_noisy:
        archive = dict(np.load(args.archive_noisy))
        got = module.run_scalar(cfg_noise, diagnostics=True)  # same Noise seed streaming
        report["checks"]["archive_p1_noisy_vs_scalar"] = _compare_results(
            type("R", (), archive)(), got, channels, exact_channels=("tick_index",)
        )
        report["checks"]["archive_p1_noisy_vs_scalar"]["archive"] = args.archive_noisy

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
            "N_total": check.get("N_total"),
            "n_ticks": check.get("n_ticks"),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
