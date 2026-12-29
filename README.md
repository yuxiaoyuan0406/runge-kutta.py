# Runge-Kutta in Python

Run Runge-Kutta methods in python.

## TOC

- [Runge-Kutta in Python](#runge-kutta-in-python)
  - [TOC](#toc)
  - [Experiments and examples](#experiments-and-examples)
    - [Spring-damping system simulation experiment](#spring-damping-system-simulation-experiment)

## Experiments and examples

All examples are placed under `examples/`

### Spring-damping system simulation experiment

Run a spring-damping system simulation with a given set of parameters.

This experiment gives the unit impulse response of a spring-damping system, and try fitting the result to an underdamped ( $0<\zeta<1$ ) second-order system.

See `examples/spring-damping/` for more details.

To run this experiment:

```bash
# in project root directory
python examples/spring-damping/spring-damping-experiment.py
```

Use your own parameters:

```bash
# in project root directory
python examples/spring-damping/spring-damping-experiment.py --param path/to/your/para.json
```

### Closed-loop MEMS accelerometer reference (V1.3 frozen)

The frozen Python/SimPy reference closed loop (scheme-A reduced P/I/D, C2V in
the loop, real plate electrostatic force, second-half duty enablement, integer
causal scheduling) lives in `examples/closed_loop/`.  See
`examples/closed_loop/README.md` for the startup instructions, the default
output contract and the timing verification script.

```bash
python examples/closed_loop/main.py \
    --config examples/closed_loop/configs/xiong-2018-baseline.json
python -m unittest discover -s tests -t .
```

The pure scalar reference runner is `module.run_scalar(config)` (no SimPy);
the SimPy and scalar references share the same `ClosedLoopModel.step()`.

The optional modular Numba backend is `module.run_numba(config)` (lazy import;
requires numba).  See `examples/closed_loop/README.md` for the comparison,
benchmark, 128 MHz functional test and noise-statistics scripts.
