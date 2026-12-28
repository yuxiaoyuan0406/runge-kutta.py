"""Phase responses from the pure white-noise sensor record.

H1 = Syx/Sxx is complex, so the phase is available from the same estimate as
the amplitude.  Phase is only meaningful where the coherence gamma^2 is high;
coherence is reported with every curve.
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

COLORS = {'ZOH': 'tab:orange', 'FOH': 'tab:green', 'RC': 'tab:red',
          'Butterworth': 'tab:purple'}
STYLES = {'ZOH': '-', 'FOH': '-', 'RC': '--', 'Butterworth': ':'}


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
        _, pyy = signal.welch(y, fs=args.fs, nperseg=args.nperseg,
                              noverlap=args.nperseg // 2)
        _, pxy = signal.csd(x, y, fs=args.fs, nperseg=args.nperseg,
                            noverlap=args.nperseg // 2)
        h = pxy / np.where(pxx > 0, pxx, np.nan)
        coherence = np.abs(pxy) ** 2 / np.where(pxx * pyy > 0, pxx * pyy, np.nan)
        return frequency, h, coherence

    frequency, h_sensor, coh_sensor = transfer(a_in, mems_g)
    # phase is only trustworthy where the coherence is high; keep 10 Hz-20 kHz
    valid = (frequency >= 10.) & (frequency <= 20000.)
    frequency = frequency[valid]
    h_sensor = h_sensor[valid]
    coh_sensor = coh_sensor[valid]
    phase_sensor = np.degrees(np.unwrap(np.angle(h_sensor)))

    figure, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    ax_top.semilogx(frequency, phase_sensor, color='0.15', lw=1.6,
                    label='sensor: a_in $\\to$ mems_out')

    probes = (100., 1000., 2000., 5000., 10000., 20000., 50000.)
    payload = {'sensor': {}, 'filters': {}, 'products': {}}

    def at(values, f0):
        j = int(np.argmin(np.abs(frequency - f0)))
        return float(values[j])

    for f0 in probes:
        j = int(np.argmin(np.abs(frequency - f0)))
        payload['sensor'][f'{f0:g}'] = {
            'phase_deg': float(phase_sensor[j]),
            'coherence': float(coh_sensor[j])}

    for label, estimate in estimates.items():
        _, h_filter, coh_filter = transfer(mems_g, estimate)
        h_filter = h_filter[valid]
        coh_filter = coh_filter[valid]
        phase_filter = np.degrees(np.unwrap(np.angle(h_filter)))
        phase_product = np.degrees(np.unwrap(np.angle(h_sensor * h_filter)))

        ax_top.semilogx(frequency, phase_filter, color=COLORS[label],
                        ls=STYLES[label], lw=1.3, label=f'{label}: mems_out $\\to$ estimate')
        ax_bottom.semilogx(frequency, phase_product, color=COLORS[label],
                           ls=STYLES[label], lw=1.4, label=f'{label}: product')

        payload['filters'][label] = {f'{f0:g}': {'phase_deg': at(phase_filter, f0),
                                                 'coherence': at(coh_filter, f0)}
                                     for f0 in probes}
        payload['products'][label] = {f'{f0:g}': {'phase_deg': at(phase_product, f0)}
                                      for f0 in probes}

    ax_top.set_ylabel('Phase [deg]')
    ax_top.set_title('Phase response: sensor and estimators')
    ax_top.grid(True, which='both')
    ax_top.legend(loc='lower left', fontsize=7.5)

    ax_bottom.set_xlabel('Frequency [Hz]')
    ax_bottom.set_ylabel('Phase [deg]')
    ax_bottom.set_title('Phase of the product $H_{sensor}\\,H_{filter}$')
    ax_bottom.grid(True, which='both')
    ax_bottom.legend(loc='lower left', fontsize=7.5)
    for axis in (ax_top, ax_bottom):
        axis.set_xlim(10., 20000.)

    figure.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    png = os.path.join(args.out, 'phase-response.png')
    figure.savefig(png, dpi=160, bbox_inches='tight')
    plt.close(figure)

    payload['figure'] = png
    payload['nperseg'] = args.nperseg
    with open(os.path.join(args.out, 'phase-response.json'), 'w',
              encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps(payload['sensor'], indent=1))
    print(f'wrote {png}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
