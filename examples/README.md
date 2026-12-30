# Examples

Code usage examples.

| Directory | Content |
|---|---|
| `spring-damping/` | Spring-damping simulation, experiments and fitting |
| `noise/` | Noise injection and Kalman filtering of the spring-damping system |
| `pid/` | PID experiments on the spring-damping system |
| `xiong-2018/` | Closed loop PID example following Xiong 2018 |
| `kalman/` | Small alpha-beta-gamma filter demo |
| `kalman_accelerometer/` | Closed loop MEMS accelerometer Kalman filter (task sheet V1.1) |
| `closed_loop/` | **Frozen V1.3 closed-loop MEMS accelerometer reference** (Python/SimPy, pure scalar, Numba) |

`kalman_accelerometer/` is a package rather than a single script: the folder
name is an identifier so that the modules can use relative imports.  See its
`README.md` and `MATH.md`.

## Frozen baseline vs legacy/prototype examples

The frozen V1.3 closed-loop baseline is **`examples/closed_loop/`** (see its
`README.md`).  The following files are kept only for historical comparison or
are known prototypes and must **not** be used as the new baseline:

| File | Status |
|---|---|
| `examples/pid/spring-damping-pid-test.py` | **Legacy reference only**: 5th-order PID (`a1..a5,b1,b2`) and legacy first-half duty. Retained unchanged as the old SimPy effective-sequence comparison source for `examples/closed_loop/verify_timing.py` (commit `0779cf6`). |
| `examples/pid/xiong-pid-test.py` | Independent PID prototype driven by a synthetic unit step; no physical Plant. |
| `examples/pid/analog-pid-test.py` | Incomplete prototype: defines `PIDSystem` but `__main__` does not instantiate it (empty run). |
| `examples/xiong-2018/main.py` | Legacy copy with old quantized PID and `ElecFeedback(area=...)` mismatch; not runnable with `xiong-2018.json`; kept for comparison only. |
| `module/pid.py` | Legacy quantized PID (`sign` quantizer, `integral1/integral2`); retained for old examples, not part of the frozen baseline. |

The new frozen reference uses the reduced P/I/D controller in
`module/controller.py`, the C2V readout chain in `module/sensor.py`, the real
plate-force actuator in `module/actuator.py` and the integer causal scheduler
in `module/model.py`.
