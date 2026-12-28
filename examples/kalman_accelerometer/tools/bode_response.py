"""Two Bode figures for the pure white-noise sensor record.

bode-intrinsic.png : sensor a_in -> mems_out  and  the four estimators
                     mems_out -> estimate
bode-cascade.png   : the four products H_sensor * H_filter

Both use util.default_freq_plot_fig for the same styling as
bode_baselines.py.  Only 10 Hz-20 kHz is drawn: above 20 kHz the sensor H1
estimate loses coherence (gamma^2 drops below 0.5).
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
FMIN, FMAX = 10., 20000.

COLORS = {'ZOH': 'tab:orange', 'FOH': 'tab:green', 'RC': 'tab:red',
          'Butterworth': 'tab:purple'}
STYLES = {'ZOH': '-', 'FOH': '-', 'RC': '--', 'Butterworth': ':'}


def curves(response):
    magnitude = 20. * np.log10(np.maximum(np.abs(response), 1e-30))
    phase = np.degrees(np.unwrap(np.angle(response)))
    return magnitude, phase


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
    parser.add_argument('-o', '--out', required=True)
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import h5py
    import matplotlib
    matplotlib.use('Agg')
    from scipy import signal

    import util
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

    zoh_config = cfgmod.load_config(args.zoh_config)
    foh_config = cfgmod.load_config(args.foh_config)
    zoh = ClosedLoopKalman.initialize(zoh_config).run(u_volts)
    foh = ClosedLoopKalman.initialize(foh_config).run(u_volts)
    a_raw = GAIN * u_volts
    rc = RCFilter(fs=args.fs, fc=args.rc_fc).process_array(a_raw)
    bw = ButterworthFilter(fs=args.fs, fc=args.bw_fc).process_array(a_raw)

    estimates = {
        'ZOH': np.asarray(zoh['acceleration']) / G,
        'FOH': np.asarray(foh['acceleration']) / G,
        'RC': np.asarray(rc) / G,
        'Butterworth': np.asarray(bw) / G,
    }

    def transfer(x, y):
        frequency, pxx = signal.welch(x, fs=args.fs, nperseg=args.nperseg,
                                      noverlap=args.nperseg // 2)
        _, pxy = signal.csd(x, y, fs=args.fs, nperseg=args.nperseg,
                            noverlap=args.nperseg // 2)
        return frequency, pxy / np.where(pxx > 0, pxx, np.nan)

    frequency, h_sensor = transfer(a_in, mems_g)
    keep = (frequency >= FMIN) & (frequency <= FMAX)
    frequency = frequency[keep]
    h_sensor = h_sensor[keep]

    os.makedirs(args.out, exist_ok=True)
    summary = {'sensor': {}, 'filters': {}, 'products': {}}
    probes = (100., 1000., 2000., 5000., 10000., 20000.)

    def record(response):
        magnitude, phase = curves(response)
        out = {}
        for f0 in probes:
            j = int(np.argmin(np.abs(frequency - f0)))
            out[f'{f0:g}'] = {'mag_db': float(magnitude[j]),
                              'phase_deg': float(phase[j])}
        return out

    # --- intrinsic ---------------------------------------------------
    figure, (ax_mag, ax_phase) = util.default_freq_plot_fig(
        title='Bode: sensor ($a_{in}\\to$ mems_out) and estimators (mems_out $\\to$ estimate)')
    magnitude, phase = curves(h_sensor)
    ax_mag.plot(frequency, magnitude, color='0.15', lw=1.6, label='sensor')
    ax_phase.plot(frequency, phase, color='0.15', lw=1.6, label='sensor')
    summary['sensor'] = record(h_sensor)

    for label, estimate in estimates.items():
        _, h_filter = transfer(mems_g, estimate)
        h_filter = h_filter[keep]
        magnitude, phase = curves(h_filter)
        ax_mag.plot(frequency, magnitude, color=COLORS[label],
                    ls=STYLES[label], lw=1.3, label=label)
        ax_phase.plot(frequency, phase, color=COLORS[label],
                      ls=STYLES[label], lw=1.3, label=label)
        summary['filters'][label] = record(h_filter)

    for axis in (ax_mag, ax_phase):
        axis.set_xlim(FMIN, FMAX)
        axis.grid(True, which='both')
        axis.legend(loc='lower left', fontsize=7)
    ax_mag.set_ylabel('Magnitude [dB]')
    ax_phase.set_ylabel('Phase [deg]')
    ax_mag.set_ylim(-80., 20.)
    figure.tight_layout()
    png_intrinsic = os.path.join(args.out, 'bode-intrinsic.png')
    figure.savefig(png_intrinsic, dpi=200, bbox_inches='tight')

    # --- cascade -----------------------------------------------------
    figure, (ax_mag, ax_phase) = util.default_freq_plot_fig(
        title='Bode: cascade $H_{sensor}\\,H_{filter}$ ($a_{in}\\to$ estimate)')
    for label, estimate in estimates.items():
        _, h_filter = transfer(mems_g, estimate)
        h_filter = h_filter[keep]
        product = h_sensor * h_filter
        magnitude, phase = curves(product)
        ax_mag.plot(frequency, magnitude, color=COLORS[label],
                    ls=STYLES[label], lw=1.4, label=label)
        ax_phase.plot(frequency, phase, color=COLORS[label],
                      ls=STYLES[label], lw=1.4, label=label)
        summary['products'][label] = record(product)

    for axis in (ax_mag, ax_phase):
        axis.set_xlim(FMIN, FMAX)
        axis.grid(True, which='both')
        axis.legend(loc='lower left', fontsize=7)
    ax_mag.set_ylabel('Magnitude [dB]')
    ax_phase.set_ylabel('Phase [deg]')
    ax_mag.set_ylim(-80., 20.)
    figure.tight_layout()
    png_cascade = os.path.join(args.out, 'bode-cascade.png')
    figure.savefig(png_cascade, dpi=200, bbox_inches='tight')

    summary['figures'] = [png_intrinsic, png_cascade]
    with open(os.path.join(args.out, 'bode-response.json'), 'w',
              encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f'wrote {png_intrinsic}')
    print(f'wrote {png_cascade}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
