"""Separate time-domain, ASD and amplitude-frequency figures for the
white-noise input experiment.

Reads the signals saved by white_noise_test.py (white-noise-signals.npz) and
writes three figures:

* time-domain.png          first 10 ms of the five outputs
* noise-asd.png            ASD of the five outputs
* frequency-response.png   |H(f)| from the input acceleration to each output,
                           estimated as Pyx/Pxx on the white-noise record
                           (RC and Butterworth analytic curves overlaid)
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
G = 9.80665

COLORS = {
    'PID raw': 'tab:blue',
    'ZOH': 'tab:orange',
    'FOH': 'tab:green',
    'RC': 'tab:red',
    'Butterworth': 'tab:purple',
}
STYLES = {'PID raw': '-', 'ZOH': '-', 'FOH': '-', 'RC': '--', 'Butterworth': ':'}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default=REPO)
    parser.add_argument('--npz', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--nperseg', type=int, default=8192)
    parser.add_argument('--start', type=float, default=0.01)
    parser.add_argument('--rc-fc', type=float, default=1000.)
    parser.add_argument('--bw-fc', type=float, default=1000.)
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from scipy import signal

    from util.asd import asd_fn
    from util.baseline_filters import ButterworthFilter, RCFilter

    data = np.load(args.npz)
    t = data['t']
    fs = float(1. / (t[1] - t[0]))
    start = int(args.start * fs)

    signals = {
        'PID raw': data['pid'],
        'ZOH': data['zoh'],
        'FOH': data['foh'],
        'RC': data['rc'],
        'Butterworth': data['bw'],
    }

    os.makedirs(args.out, exist_ok=True)

    # --- time domain -------------------------------------------------
    figure, axis = plt.subplots(figsize=(11, 5.5))
    window = t < 0.01
    for label, sig in signals.items():
        axis.plot(t[window] * 1e3, sig[window] / G, lw=0.8,
                  color=COLORS[label], ls=STYLES[label], label=label)
    axis.set_xlabel('Time [ms]')
    axis.set_ylabel('a [g]')
    axis.set_title('Response to 1 g RMS white measurement noise (first 10 ms)')
    axis.legend(loc='upper right', fontsize=8)
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, 'time-domain.png'), dpi=160,
                   bbox_inches='tight')
    plt.close(figure)

    # --- noise ASD ---------------------------------------------------
    figure, axis = plt.subplots(figsize=(11, 6))
    probes = (10., 100., 1000., 5000., 20000.)
    summary = {}
    for label, sig in signals.items():
        frequency, psd = signal.welch(sig[start:] / G, fs=fs,
                                      nperseg=args.nperseg,
                                      noverlap=args.nperseg // 2,
                                      scaling='density', detrend='constant')
        asd = np.sqrt(psd)
        axis.semilogx(frequency, 20. * np.log10(np.maximum(asd, 1e-30)), lw=0.9,
                      color=COLORS[label], ls=STYLES[label], label=label)
        at = {}
        for f0 in probes:
            j = int(np.argmin(np.abs(frequency - f0)))
            at[f'{f0:g}'] = float(20. * np.log10(max(asd[j], 1e-30)))
        band = frequency >= 0.1
        summary[label] = {
            'rms_g': float(np.std(sig[start:]) / G),
            'asd_band_dbg': float(10. * np.log10(np.mean(psd[band]))),
            'asd_at_hz': at,
        }
    axis.set_xlabel('Frequency [Hz]')
    axis.set_ylabel('ASD [dBg/$\\sqrt{Hz}$]')
    axis.set_xlim(0.1, fs / 2.)
    axis.set_ylim(-200, 0)
    axis.grid(True, which='both')
    axis.legend(loc='lower left', fontsize=8)
    axis.set_title('Output ASD under white measurement noise')
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, 'noise-asd.png'), dpi=160,
                   bbox_inches='tight')
    plt.close(figure)

    # --- amplitude-frequency response --------------------------------
    x = signals['PID raw'][start:]
    figure, axis = plt.subplots(figsize=(11, 6))
    response = {}
    for label in ('ZOH', 'FOH', 'RC', 'Butterworth'):
        y = signals[label][start:]
        frequency, pxx = signal.welch(x, fs=fs, nperseg=args.nperseg,
                                      noverlap=args.nperseg // 2)
        _, pxy = signal.csd(x, y, fs=fs, nperseg=args.nperseg,
                            noverlap=args.nperseg // 2)
        magnitude = np.abs(pxy / np.where(pxx > 0, pxx, np.nan))
        axis.semilogx(frequency[1:], 20. * np.log10(np.maximum(magnitude[1:], 1e-6)),
                      lw=1.0, color=COLORS[label], ls=STYLES[label], label=label)
        at = {}
        for f0 in probes:
            j = int(np.argmin(np.abs(frequency - f0)))
            at[f'{f0:g}'] = float(20. * np.log10(max(magnitude[j], 1e-6)))
        response[label] = at

    fc = np.logspace(np.log10(1.), np.log10(fs / 2. * 0.999), 400)
    rc = RCFilter(fs=fs, fc=args.rc_fc)
    bw = ButterworthFilter(fs=fs, fc=args.bw_fc)
    axis.semilogx(fc, 20. * np.log10(np.abs(rc.frequency_response(fc))),
                  color='0.6', lw=0.8, ls='--', label='RC analytic')
    axis.semilogx(fc, 20. * np.log10(np.abs(bw.frequency_response(fc))),
                  color='0.6', lw=0.8, ls=':', label='Butterworth analytic')

    axis.set_xlabel('Frequency [Hz]')
    axis.set_ylabel('$|H(f)|$ [dB]')
    axis.set_xlim(1., fs / 2.)
    axis.set_ylim(-80, 10)
    axis.grid(True, which='both')
    axis.legend(loc='lower left', fontsize=8)
    axis.set_title('Amplitude response from acceleration input to each estimate')
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, 'frequency-response.png'), dpi=160,
                   bbox_inches='tight')
    plt.close(figure)

    payload = {'npz': os.path.abspath(args.npz), 'nperseg': args.nperseg,
               'methods': summary, 'response_db': response}
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
