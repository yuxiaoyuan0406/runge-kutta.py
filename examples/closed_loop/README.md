# Closed-loop MEMS accelerometer reference (P1, V1.3 frozen)

This package is the frozen Python/SimPy reference closed loop for the
`numba-python` branch:

* Plant: spring-damper RK4 (task book 3.1), thermal noise injected on the
  velocity increment after the RK4 average with one-sided ASD convention.
* Sensor: C2V readout actually in the loop; optional readout-noise injection
  at the C2V output end and optional ADC adapter (baseline: noise off, ADC
  pass-through).
* Controller: scheme A continuous-output P/I/D reduced to `a1=9.0` (P),
  `a2=28.0` (difference/D), `a3=1.667` (I); `I += e_prev`, difference not
  divided by `dt`; no `a4/a5/b1/b2`.
* Actuator: real top/bottom plate electrostatic force with duty gating; the
  **second half** of each feedback period is enabled; disabled phase keeps
  the `v_ref` residual force.
* Scheduler: integer micro-step `n`, time `t = n * dt_mech`, explicit causal
  order `Mechanical -> Controller -> Feedback phase`, no 1 ns / 2 ns offsets.

## Run

From the repository root on the remote machine:

```bash
PY=/home/dennis/anaconda3/envs/simu/bin/python

# Default closed-loop run (1/128 MHz mechanical step, 0.008 s = 1,024,000 steps;
# matches the MATLAB comparison case; use --no-noise for zero-noise pointwise runs)
$PY examples/closed_loop/main.py \
    --config examples/closed_loop/configs/xiong-2018-baseline.json

# Short deterministic reference (e.g. 0.002 s) with diagnostics saved
$PY examples/closed_loop/main.py \
    --config examples/closed_loop/configs/xiong-2018-baseline.json \
    --duration 0.002 --no-noise --diagnostics \
    --out data/closed_loop_reference/short_deterministic --save
```

`parameters/xiong-2018.json` can also be passed directly to `--config`
(deterministic zero-noise defaults for timing/input keys not present there);
the explicit baseline config above defaults to `mechanic_dt = 1/128 MHz`
(`7.8125e-09 s`), `runtime = 0.008 s` (1,024,000 mechanical steps,
1,024 PID ticks at 128 kHz), 125 Hz / 1 g input (`9.80665 m/s^2` peak) and
thermal noise `1 ug/sqrt(Hz)`.  The MATLAB data comparison (zero noise)
corresponds to `--no-noise` or `thermal_noise_asd = 0`.

## Default output (task book 5.6)

`System.result` provides:

| channel | shape | unit |
|---|---|---|
| `x` | `(N,)` every mechanical step, `N = runtime / mechanic_dt` | m |
| `pid_cmd` | `(N / R_pid,)` every PID tick | PID command (V-equivalent) |
| `v_meas` | `(N / R_pid,)` measurement seen by the PID at that tick | V |
| `tick_index` | `(N / R_pid,)` integer micro-step index `n` of each tick | — |
| `final_state` | `(2,)` final `[x, v]` | m, m/s |
| `metadata` | config snapshot, seed, backend, counts, wall time, peak RSS | — |

Optional diagnostics (`diagnostics=True`; default off): `v`, `elec_force`,
`feedback_accel`, `thermal_noise`, `enabled`, all of length `N`.  The switch
only controls recording; it does not change physics, scheduling or RNG.

For 128 MHz functional testing pass a config with `mechanic_dt = 1/128e6`
and `runtime = 1.024` (frozen count `N = 131,072,000`; `R_pid = R_fb = 1000`,
`N_on = 500`).  It is a functional test only, no thermal-runtime target.

## Timing verification against the legacy SimPy reference

```bash
$PY examples/closed_loop/verify_timing.py \
    --out reports/p1_legacy_vs_integer_timing.json
```

This imports the legacy `examples/pid/spring-damping-pid-test.py` from commit
`0779cf6`, runs 64 mechanical steps and records the effective `_enabled`
sequence and PID tick times.  Result: mechanical -> PID order already matches
the frozen integer rule (PID reads snapshot `s_{32k}`, new command effective
from step `32k+1`); the legacy first-half duty is superseded by the frozen
second-half duty (`(n % 32) >= 16`) as an explicit V1.2 model revision.

## Tests

```bash
$PY -m unittest discover -s tests -t . -v
```

## Pure scalar reference (P2) and equivalence report

The pure scalar runner has no SimPy dependency:

```python
import json, module
cfg = json.load(open("examples/closed_loop/configs/xiong-2018-baseline.json"))
result = module.run_scalar(cfg)          # default diagnostics off
```

`module.run_scalar(..., thermal_noise_samples=arr)` accepts an explicit
pre-generated noise sample array shared across backends; `module.System(...)`
accepts the same argument.  `module.set_diag_save(True)` / `get_diag_save()`
is the recorder-only global diagnostic switch (default off; read at model
construction; explicit `diagnostics=` overrides).  Open-loop sub-models can
set `enable_feedback=False` and/or `enable_pid=False`.

```bash
$PY examples/closed_loop/compare_reference.py --duration 0.002 \
    --archive-deterministic data/closed_loop_reference/p1_short_deterministic/result.npz \
    --archive-noisy data/closed_loop_reference/p1_short_noisy_seed9784/result.npz \
    --out /tmp/p2_reference_equivalence.json
```

## Numba backend (P3)

The modular Numba backend lives in `module/numba_backend.py` and is reached
through the lazy entry `module.run_numba(config, ...)` / `module.warmup_numba()`.
Each module formula is an independently compiled `@njit` wrapper of the same
pure scalar function; the compiled scheduler only composes them in integer
causal order.  Thermal noise is a pre-generated PCG64 block
(`Noise.fill_normal_chunk(N)`, identical to sequential `next()` draws).

```bash
$PY examples/closed_loop/compare_numba.py --duration 0.002 --out /tmp/p3_numba_equivalence.json
$PY examples/closed_loop/benchmark_numba.py --duration 1.024 --repeat 2 --out /tmp/p3_bench_standard.json
$PY examples/closed_loop/benchmark_numba.py --duration 1.024 --repeat 1 --skip-warmup --out /tmp/p3_bench_cold.json
$PY examples/closed_loop/functional_128mhz.py --duration 1.024 --out /tmp/p3_128mhz.json
$PY examples/closed_loop/verify_noise_stats.py --duration 10.24 --out /tmp/p3_noise_stats.json
$PY examples/closed_loop/compare_extended_stats.py --duration 10.24 --out /tmp/extended_scalar_vs_numba.json
```

Limitations of the Numba backend (clear `NotImplementedError`, Python
references remain available): default sine external acceleration only;
pass-through ADC only; readout noise only through `readout_noise_asd` (explicit
PCG64 block); no custom Python callbacks or FSM controller.

### Controller / command-quantizer plugin boundary (Python references)

`module.System`, `module.run_scalar` and `ClosedLoopModel` accept:

- `controller`: optional object implementing `tick(measurement, target) -> command`
  (and optionally `get_state()` / `reset()`).  Default:
  `module.controller.PIDController`.
- `command_quantizer`: optional callable or object with `quantize(command)` /
  `map(command)` applied between the controller output and the actuator
  command (default identity).  The recorded `pid_cmd` remains the raw
  controller output; the actuator receives the mapped physical command.

This is the extension point reserved for future FSM / quantized-feedback
controllers and output quantizers.  It does not implement FSM or any concrete
quantization algorithm in this round.  The Numba backend supports only the
built-in reduced P/I/D controller and identity quantizer; passing a custom
controller or quantizer to `run_numba` raises `NotImplementedError`.  Explicit
readout-noise sample arrays are not added to the Numba API in this round
(baseline readout noise remains off; configured `readout_noise_asd` is
supported as a PCG64 block).
