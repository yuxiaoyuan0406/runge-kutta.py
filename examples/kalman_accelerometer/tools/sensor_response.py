"""Sensor and estimator amplitude responses from the pure white-noise input run.

The Simulink export provides a_in (the external acceleration, g, at the 128 MHz
base rate) and mems_out (the closed-loop PID output, 128 kHz).  a_in is
anti-alias filtered by block averaging 1000 samples, which preserves the PSD at
low frequency and avoids the 1000x aliasing of plain decimation.

H_sensor   = S(y, x) / S(x, x),  x = a_in (g),  y = mems_out (g)
H_filter   = S(est, u) / S(u, u), u = mems_out (g)  -> estimator alone
H_chain    = S(est, a_in) / S(a_in, a_in)           -> sensor + estimator

The figure overlays the sensor response with the four estimators.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
G = 9.80665
GAIN = 5.26084142394824
LSB = 1.068115234375e-4


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default=REPO)
    parser.add_argument('--mat', required=True)
    parser.add_argument('--zoh-config', required=True)
    parser.add_argument('--foh-config', required=True)
    parser.add_argument('--rc-fc', type=float, default=1000.)
    parser.add_argument('--bw-fc', type=float, default=1000.)
    parser.add_argument('--nperseg', type=int, default=8192)
    parser.add_argument('--fs', type=float, default=128000.)
    parser.add_argument('--synthetic-npz', default=None,
                        help='white-noise test signals, overlaid as thin lines')
    parser.add_argument('-o', '--out', required=True)
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import h5py
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from scipy import signal

    from examples.kalman_accelerometer import config as cfgmod
    from examples.kalman_accelerometer.kalman import ClosedLoopKalman
    from util.baseline_filters import ButterworthFilter, RCFilter

    with h5py.File(args.mat, 'r') as handle:
        codes = handle['#refs#/V'][()].ravel()
        a_high = handle['#refs#/y'][()].ravel()
    n = codes.size - 1
    a_in = a_high[:n * 1000].reshape(n, 1000).mean(axis=1)
    mems_g = codes[:n] * LSB * GAIN / G
    u_volts = codes[:n] * LSB
    print(f'{n} samples, {n / args.fs:.3f} s, a_in rms {a_in.std():.4e} g, '
          f'mems_out rms {mems_g.std():.4e} g', flush=True)

    fs = args.fs

    def transfer(x, y):
        frequency, pxx = signal.welch(x, fs=fs, nperseg=args.nperseg,
                                      noverlap=args.nperseg // 2)
        _, pxy = signal.csd(x, y, fs=fs, nperseg=args.nperseg,
                            noverlap=args.nperseg // 2)
        return frequency, pxy / np.where(pxx > 0, pxx, np.nan)

    zoh_config = cfgmod.load_config(args.zoh_config)
    foh_config = cfgmod.load_config(args.foh_config)
    zoh = ClosedLoopKalman.initialize(zoh_config).run(u_volts)
    foh = ClosedLoopKalman.initialize(foh_config).run(u_volts)
    a_raw = GAIN * u_volts
    rc = RCFilter(fs=fs, fc=args.rc_fc).process_array(a_raw)
    bw = ButterworthFilter(fs=fs, fc=args.bw_fc).process_array(a_raw)

    estimates = {
        'ZOH': (np.asarray(zoh['acceleration']) / G, 'tab:orange', '-'),
        'FOH': (np.asarray(foh['acceleration']) / G, 'tab:green', '-'),
        'RC': (np.asarray(rc) / G, 'tab:red', '--'),
        'Butterworth': (np.asarray(bw) / G, 'tab:purple', ':'),
    }

    synthetic = {}
    if args.synthetic_npz:
        saved = np.load(args.synthetic_npz)
        t_syn = saved['t']
        step = int(round((t_syn[1] - t_syn[0]) * fs))
        x_syn = saved['pid'][::max(step, 1)] / G
        for label, key in (('ZOH', 'zoh'), ('FOH', 'foh'), ('RC', 'rc'),
                           ('Butterworth', 'bw')):
            y_syn = saved[key][::max(step, 1)] / G
            _, h_syn = transfer(x_syn, y_syn)
            synthetic[label] = 20. * np.log10(np.maximum(np.abs(h_syn), 1e-12))

    frequency, h_sensor = transfer(a_in, mems_g)
    sensor_db = 20. * np.log10(np.maximum(np.abs(h_sensor), 1e-12))

    filters = {}
    chains = {}
    check = {}
    for label, (estimate, _, _) in estimates.items():
        _, h_filter = transfer(mems_g, estimate)
        filters[label] = 20. * np.log10(np.maximum(np.abs(h_filter), 1e-12))
        product_db = 20. * np.log10(np.maximum(np.abs(h_sensor * h_filter), 1e-12))
        chains[label] = product_db
        _, h_direct = transfer(a_in, estimate)
        direct_db = 20. * np.log10(np.maximum(np.abs(h_direct), 1e-12))
        mask = (frequency >= 10.) & (frequency <= 20000.)
        check[label] = float(np.max(np.abs(product_db[mask] - direct_db[mask])))

    os.makedirs(args.out, exist_ok=True)
    probes = (10., 100., 500., 1000., 2000., 5000., 10000., 20000., 50000.)

    def at(curve, f0):
        j = int(np.argmin(np.abs(frequency - f0)))
        return float(curve[j])

    figure, (ax_sensor, ax_chain) = plt.subplots(2, 1, figsize=(11, 9),
                                                 sharex=True)
    ax_sensor.semilogx(frequency, sensor_db, color='0.15', lw=1.6,
                       label='sensor: a_in $\\to$ mems_out')
    for label, (_, color, style) in estimates.items():
        ax_sensor.semilogx(frequency, filters[label], color=color, ls=style,
                           lw=1.4, label=f'{label}: this run')
    ax_sensor.set_ylabel('$|H(f)|$ [dB]')
    ax_sensor.set_title('Sensor and estimator amplitude responses '
                        '(pure white-noise input)')
    ax_sensor.set_ylim(-80, 20)
    ax_sensor.grid(True, which='both')
    ax_sensor.legend(loc='lower left', fontsize=7.5)

    ax_chain.semilogx(frequency, sensor_db, color='0.15', lw=1.6,
                      label='sensor: a_in $\\to$ mems_out')
    for label, (_, color, style) in estimates.items():
        ax_chain.semilogx(frequency, chains[label], color=color, ls=style,
                          lw=1.0, label=f'{label}: product')
    ax_chain.set_xlabel('Frequency [Hz]')
    ax_chain.set_ylabel('$|H(f)|$ [dB]')
    ax_chain.set_title('Product |H_sensor . H_filter|: a_in $\\to$ estimate')
    ax_chain.set_xlim(1., fs / 2.)
    ax_chain.set_ylim(-80, 20)
    ax_chain.grid(True, which='both')
    ax_chain.legend(loc='lower left', fontsize=7.5)
    figure.tight_layout()
    png = os.path.join(args.out, 'sensor-and-filter-response.png')
    figure.savefig(png, dpi=160, bbox_inches='tight')
    plt.close(figure)

    png_compare = None
    if synthetic:
        figure2, axis2 = plt.subplots(figsize=(11, 5.5))
        for label, (_, color, style) in estimates.items():
            axis2.semilogx(frequency, filters[label], color=color, ls='-',
                           lw=1.2, label=f'{label} (this run)')
            axis2.semilogx(frequency, synthetic[label], color=color, ls=':',
                           lw=1.0, label=f'{label} (synthetic)')
        axis2.set_xlabel('Frequency [Hz]')
        axis2.set_ylabel('$|H(f)|$ [dB]')
        axis2.set_xlim(1., fs / 2.)
        axis2.set_ylim(-80, 20)
        axis2.grid(True, which='both')
        axis2.legend(loc='lower left', fontsize=7.5)
        axis2.set_title('Estimator response: real white-noise run vs synthetic 1 g input')
        figure2.tight_layout()
        png_compare = os.path.join(args.out, 'filter-vs-synthetic.png')
        figure2.savefig(png_compare, dpi=160, bbox_inches='tight')
        plt.close(figure2)

    payload = {
        'samples': int(n), 'fs': fs, 'nperseg': args.nperseg,
        'input': {'rms_g': float(a_in.std())},
        'sensor_db': {f'{f0:g}': at(sensor_db, f0) for f0 in probes},
        'filter_db': {k: {f'{f0:g}': at(v, f0) for f0 in probes}
                      for k, v in filters.items()},
        'chain_db': {k: {f'{f0:g}': at(v, f0) for f0 in probes}
                     for k, v in chains.items()},
        'product_vs_direct_max_db': check,
        'synthetic_db': {k: {f'{f0:g}': at(v, f0) for f0 in probes}
                         for k, v in synthetic.items()},
        'figure': png,
    }
    with open(os.path.join(args.out, 'sensor-and-filter-response.json'), 'w',
              encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({k: payload[k] for k in ('sensor_db', 'filter_db')},
                     indent=2, ensure_ascii=False))
    print(f'wrote {png}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
