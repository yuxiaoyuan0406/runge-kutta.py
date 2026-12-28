"""Feed a synthetic white-noise PID output to the estimators.

The PID output is modelled as 128 kHz white Gaussian noise whose
acceleration equivalent has an RMS of 1 g:

    sigma_a = 9.80665 m/s^2
    sigma_u = sigma_a / 5.26084142394824 = 1.8642 V
    sigma_code = sigma_u / 1.068115234375e-4 = 17453 codes

There is no external acceleration in this thought experiment (the truth is
zero), so the output of each estimator is its response to pure measurement
noise: the Kalman filters are driven by the model, the two low pass baselines
by their cutoff.

Writes a JSON summary and two figures into the output directory.
"""
import argparse
import json
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

G = 9.80665
GAIN = 5.26084142394824        # (m/s^2) per V
LSB = 1.068115234375e-4        # V per code
ALPHA, BETA = 37., 28.         # PID noise shaping in the model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default=REPO)
    parser.add_argument('--zoh-config', required=True)
    parser.add_argument('--foh-config', required=True)
    parser.add_argument('--samples', type=int, default=131073)
    parser.add_argument('--fs', type=float, default=128000.)
    parser.add_argument('--rms-g', type=float, default=1.0)
    parser.add_argument('--rc-fc', type=float, default=1000.)
    parser.add_argument('--bw-fc', type=float, default=1000.)
    parser.add_argument('--seed', type=int, default=20261207)
    parser.add_argument('--q-a', type=float, default=None)
    parser.add_argument('--q-j', type=float, default=None)
    parser.add_argument('-o', '--out', required=True)
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    from examples.kalman_accelerometer import config as cfgmod
    from examples.kalman_accelerometer.kalman import ClosedLoopKalman
    from util.asd import asd_fn
    from util.baseline_filters import ButterworthFilter, RCFilter

    n = args.samples
    fs = args.fs
    t = np.arange(n) / fs

    sigma_a = args.rms_g * G
    sigma_u = sigma_a / GAIN
    sigma_code = sigma_u / LSB
    rng = np.random.default_rng(args.seed)
    u = rng.normal(0., sigma_u, n)          # volts
    codes = u / LSB
    a_raw = GAIN * u                         # m/s^2

    # The model splits the measurement noise into alpha*r (R) and the
    # correlated beta part (Q_cl), so sigma_n2 = var(u) / (alpha^2 + beta^2).
    sigma_n2 = sigma_u ** 2 / (ALPHA ** 2 + BETA ** 2)

    zoh_config = cfgmod.load_config(args.zoh_config)
    foh_config = cfgmod.load_config(args.foh_config)
    if args.q_a is not None:
        zoh_config.q_a = float(args.q_a)
    if args.q_j is not None:
        foh_config.q_j = float(args.q_j)
    for config in (zoh_config, foh_config):
        config.sigma_n2 = float(sigma_n2)
        config.r = float(sigma_n2)
        config.R = float(config.alpha ** 2 * config.r)

    zoh = ClosedLoopKalman.initialize(zoh_config).run(u)
    foh = ClosedLoopKalman.initialize(foh_config).run(u)

    rc = RCFilter(fs=fs, fc=args.rc_fc).process_array(a_raw)
    bw = ButterworthFilter(fs=fs, fc=args.bw_fc).process_array(a_raw)

    signals = {
        'PID raw': a_raw,
        'ZOH': np.asarray(zoh['acceleration']),
        'FOH': np.asarray(foh['acceleration']),
        'RC': np.asarray(rc),
        'Butterworth': np.asarray(bw),
    }
    start = int(0.01 * fs)
    results = {}
    for label, signal in signals.items():
        steady = signal[start:]
        frequency, asd, floor = asd_fn(steady / G, 0.1, fs / 2., fs=fs)
        probes = (1., 10., 100., 1000., 10000.)
        asd_at = {}
        for f0 in probes:
            j = int(np.argmin(np.abs(frequency - f0)))
            asd_at[f'{f0:g}'] = float(20. * np.log10(max(asd[j], 1e-30)))
        results[label] = {
            'rms_g': float(np.std(steady) / G),
            'rms_m_s2': float(np.std(steady)),
            'asd_floor_dbg': float(floor),
            'asd_peak_dbg': float(20. * np.log10(max(asd.max(), 1e-30))),
            'asd_at_hz': asd_at,
        }
        print(f'{label:12s} rms {results[label]["rms_g"]:.4e} g  '
              f'band ASD {results[label]["asd_floor_dbg"]:.1f} dBg', flush=True)

    zoh_nis = None
    nu = np.asarray(zoh['innovation'])[start:]
    s = np.asarray(zoh['innovation_cov'])[start:]
    if nu.size and np.mean(s) > 0:
        zoh_nis = float(np.mean(nu ** 2) / np.mean(s))

    os.makedirs(args.out, exist_ok=True)

    figure, axis = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    window = t < 0.01
    for label, signal in signals.items():
        axis[0].plot(t[window] * 1e3, signal[window] / G, lw=0.8, label=label)
    axis[0].set_ylabel('a [g]')
    axis[0].set_title('First 10 ms: response to 1 g RMS white measurement noise')
    axis[0].legend(loc='upper right', fontsize=8)
    axis[0].grid(True)

    for label, signal in signals.items():
        frequency, asd, _ = asd_fn(signal[start:] / G, 0.1, fs / 2., fs=fs)
        axis[1].semilogx(frequency, 20. * np.log10(np.maximum(asd, 1e-30)),
                         lw=0.9, label=label)
    axis[1].set_xlabel('Frequency [Hz]')
    axis[1].set_ylabel('ASD [dBg/$\\sqrt{Hz}$]')
    axis[1].set_xlim(0.1, fs / 2.)
    axis[1].set_ylim(-200, 0)
    axis[1].grid(True, which='both')
    axis[1].legend(loc='lower left', fontsize=8)
    figure.tight_layout()
    png = os.path.join(args.out, 'white-noise-response.png')
    figure.savefig(png, dpi=160, bbox_inches='tight')
    plt.close(figure)

    payload = {
        'input': {
            'samples': int(n), 'fs': fs, 'rms_g': args.rms_g,
            'sigma_a_m_s2': float(sigma_a), 'sigma_u_v': float(sigma_u),
            'sigma_code': float(sigma_code), 'variance_code2': float(sigma_code ** 2),
            'asd_g_per_sqrt_hz': float(sigma_a / np.sqrt(fs / 2.) / G),
            'asd_dbg': float(20. * np.log10(sigma_a / np.sqrt(fs / 2.) / G)),
        },
        'sigma_n2': float(sigma_n2), 'R': float(zoh_config.R),
        'filter_cutoffs_hz': {'rc': args.rc_fc, 'bw': args.bw_fc},
        'methods': results, 'zoh_nis': zoh_nis,
        'figure': png,
    }
    with open(os.path.join(args.out, 'white-noise-response.json'), 'w',
              encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    np.savez(os.path.join(args.out, 'white-noise-signals.npz'), t=t, u=u,
             pid=a_raw, zoh=signals['ZOH'], foh=signals['FOH'],
             rc=signals['RC'], bw=signals['Butterworth'])
    print(f'wrote {png}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
