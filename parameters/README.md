# Parameters

This directory contains legacy and reference parameter files for the
spring-damping / MEMS closed-loop simulations.  The frozen V1.3 closed-loop
baseline uses **`xiong-2018.json`** as the reference parameter source and the
explicit, complete baseline config
**`examples/closed_loop/configs/xiong-2018-baseline.json`** (default timing:
1/128 MHz mechanical step, 0.008 s, scheme-A reduced P/I/D, C2V, real plate force, second-half duty
0.5, 125 Hz / 1 g sine, thermal noise `1 ug/sqrt(Hz)`, seed 9784, readout
noise off, ADC pass-through).

| File | Status | Consumers | Required/notable keys and gaps |
|---|---|---|---|
| `xiong-2018.json` | **Reference parameter source** for the frozen V1.3 baseline | `examples/closed_loop/` (values copied into the explicit baseline config); legacy `examples/pid/spring-damping-pid-test.py --param`; `examples/pid/analog-pid-test.py` | Mechanical (`mass`, `spring_coef`, `damping_coef`, `initial_state`, `mechanic_dt`, `samp_rate`, `runtime`), PID coefficients `a1..a5,b1,b2` (frozen baseline uses only `a1=9.0, a2=28.0, a3=1.667`; `a4/a5/b1/b2` discarded), C2V (`C0`, `Cf`, `gap`, `v_ref`) and `duty_cycle`. No `area` (C2V needs `C0`). `runtime=2.0` and `mechanic_dt=2.44140625e-7` in this file are not the default comparison timing; the baseline config uses `runtime=0.008` and `mechanic_dt=7.8125e-9` (1/128MHz). Missing timing/input keys (`fs_pid`, `fs_sense`, `fs_feedback`, external sine amplitude/frequency, thermal noise ASD/seed, readout noise) are supplied by `examples/closed_loop/configs/xiong-2018-baseline.json` or by `module.System` defaults. |
| `default.json` | **Legacy**, not a valid new closed-loop config | Old `module.System` parameter contract; old `spring-damping-pid-test.py` default `--param` | Uses legacy `kp/ki1/ki2/kd/pid_target` and `area`; lacks `C0`, `Cf`, `duty_cycle`, `a1/a2/a3`; `area=1.7388e-6 m^2`, `gap=3e-6 m` correspond to `C0 = area*e0/gap ≈ 5.131887e-12 F` (`e0=8.854187817e-12`). It cannot be used unchanged with the new `module.System` (explicit `KeyError` lists missing keys). |
| `default-pid.json` | **Incomplete / unused**, not a valid closed-loop config | None in the current scripts | Missing `mechanic_dt`, PID gains (`a1/a2/a3` or legacy `kp/ki*`), `pid_target`, `C0`, `Cf`, `duty_cycle`; `area=1.7388e-6 m^2`, `gap=1.5e-6 m` imply `C0 ≈ 1.026377e-11 F`. |
| `default-noise.json` | Noise-experiment config | Noise examples | Contains `thermal_noise_level`, `observ_noise_level` and legacy PID/C2V fields; no frozen scheme-A/noise-key contract; not a closed-loop baseline. |
| `ion-mems.json` | **Historical** parameter set | None / old experiments | Has `mechanic_dt`, `mass`, `spring_coef`, `damping_coef`, `gap`, `area`, etc.; lacks `samp_rate`, `C0`/`Cf`/`v_ref`, PID coefficients; `area=1.03041e-5 m^2`, `gap=1.545e-6 m` imply `C0 ≈ 5.905142e-11 F`. Not the current baseline. |
| `default.yaml` | **Legacy** | None in current scripts | Old format/keys; not consumed by the frozen reference. |

Notes:
- `e0 = 8.854187817e-12 F/m`; for legacy `area`-based configs the equivalent
  `C0 = area * e0 / gap`.  The new actuator/C2V modules consume `C0`, `Cf`,
  `gap`, `v_ref` directly (no implicit `area` guessing).
- Never treat a file missing required keys as silently usable: `module.System`
  / `ClosedLoopModel` / `run_scalar` / `run_numba` raise an explicit error
  listing missing keys.
- The frozen parameter values and their provenance are documented in the
  workspace report `reports/mems_closed_loop_optimization/01_闭环基准冻结表.md`.
