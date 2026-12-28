"""Re-estimate the noise covariance and rescan q on the new dataset.

Two jobs, both printed as JSON lines so the numbers can be collected:

1. ``--estimate-R``: measurement noise variance from the data.  The excitation
   is a known 125 Hz sine, so the residual of ``u`` after removing it is the
   measurement noise; its variance is a direct estimate of ``sigma_n2`` (R).
2. ``--param q_a|q_j --q-grid ...``: steady state RMSE and NIS for each q with
   the new R.  The scan runs on the first ``--limit`` samples by default (a
   short but representative segment) so the manual selection stays quick; the
   chosen value is then verified on the full record by compare_priors.py.

This is an exploration tool, not part of the delivered package.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def estimate_R(u: np.ndarray, fs: float, frequency: float) -> dict:
    """Measurement noise variance of ``u`` after removing the known sine."""
    t = np.arange(u.size) / fs
    omega = 2. * np.pi * frequency * t
    basis = np.column_stack([np.sin(omega), np.cos(omega), np.ones_like(t)])
    coefficients, *_ = np.linalg.lstsq(basis, u, rcond=None)
    residual = u - basis @ coefficients
    second = u[2:] - 2. * u[1:-1] + u[:-2]
    return {
        'variance': float(residual.var()),
        'sigma': float(residual.std()),
        'variance_second_difference': float(second.var() / 6.),
        'lag1_autocorrelation': float(np.corrcoef(residual[:-1], residual[1:])[0, 1]),
        'amplitude': float(np.hypot(coefficients[0], coefficients[1])),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default=REPO)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--frequency', type=float, default=125.)
    parser.add_argument('--R', type=float, default=None,
                        help='Override sigma_n2; omitted keeps the configuration.')
    parser.add_argument('--param', choices=['q_a', 'q_j'], default=None)
    parser.add_argument('--q-grid', default='')
    parser.add_argument('--calibrate-R', action='store_true',
                        help='Iterate sigma_n2 until the mean NIS is close to 1.')
    parser.add_argument('--iterations', type=int, default=6)
    parser.add_argument('--limit', type=int, default=0,
                        help='Use only the first N samples, 0 keeps all.')
    parser.add_argument('--steady', default='0.01,0.99')
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    from examples.kalman_accelerometer import config as cfgmod
    from examples.kalman_accelerometer import data_adapter, evaluation
    from examples.kalman_accelerometer.kalman import ClosedLoopKalman

    config = cfgmod.load_config(args.config)
    config.data_path = args.data
    data = data_adapter.load_data(config)

    if 0 < args.limit < data.t.size:
        from dataclasses import replace

        def cut(array):
            return None if array is None else array[:args.limit]

        data = replace(data, t=data.t[:args.limit], u=data.u[:args.limit],
                       a_true=cut(data.a_true), x_true=cut(data.x_true),
                       v_true=cut(data.v_true), e_debug=cut(data.e_debug))
    u, t = data.u, data.t

    def set_sigma(value):
        config.sigma_n2 = float(value)
        config.r = float(value)
        config.R = config.alpha ** 2 * config.r

    if args.R is not None:
        set_sigma(args.R)

    if args.param is None and not args.calibrate_R:
        estimate = estimate_R(u, config.fs, args.frequency)
        print(json.dumps({'estimate_R': estimate, 'R_used': config.r,
                          'samples': int(u.size)}))
        return 0

    start, end = (float(value) for value in args.steady.split(','))
    if args.limit > 0:
        end = min(end, t[-1])
    config.test_windows = {'steady': [start, end]}
    grid = [float(value) for value in args.q_grid.split(',') if value.strip()]

    if args.calibrate_R:
        for iteration in range(args.iterations):
            estimator = ClosedLoopKalman.initialize(config)
            history = estimator.run(u)
            metrics = evaluation.evaluate(t, history, data, config, estimator.model)
            nis = float(metrics['innovation']['mean'])
            print(json.dumps({'iteration': iteration, 'sigma_n2': config.r,
                              'R': config.R, 'nis': nis,
                              'samples': int(u.size), 'window': [start, end]}))
            if abs(nis - 1.) < 0.05:
                break
            factor = max(min(nis, 1e6), 1e-6)
            set_sigma(config.r * factor)
        return 0

    for value in grid:
        if args.param == 'q_a':
            config.q_a = value
        else:
            config.q_j = value
        estimator = ClosedLoopKalman.initialize(config)
        history = estimator.run(u)
        metrics = evaluation.evaluate(t, history, data, config, estimator.model)
        steady = metrics['windows']['steady']['kalman']
        print(json.dumps({
            'param': args.param, 'value': value, 'R': config.r,
            'rmse': steady['rmse'], 'bias': steady.get('bias'),
            'sigma': steady.get('sigma'),
            'nis': metrics['innovation']['mean'],
            'samples': int(u.size),
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
