"""Three-layer evaluation of the estimators on one dataset.

Layer 1, fidelity:   RMSE, coherent (125 Hz) amplitude and phase error, and the
                     empirical transfer function H1 = Syx/Sxx from the true
                     acceleration to each estimate (gain and phase at the
                     excitation and in the low band).
Layer 2, suppression: output ASD in the in-band (10-100 Hz) and out-of-band
                     (2-20 kHz) regions, and the attenuation relative to the
                     raw PID output.
Layer 3, consistency: NIS (mean, z-std, lag-1, |z|<=2 fraction) and NEES of the
                     acceleration state against its posterior variance.

The metrics follow the references collected in refs/: coherence and transfer
function estimation (Bendat & Piersol), sensitivity/noise transfer (Astrom &
Murray), NIS/NEES (Bar-Shalom; Piche), input-referred noise (Wang 2020).
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
G = 9.80665


def band_average(frequency, values, low, high):
    mask = (frequency >= low) & (frequency <= high)
    if not np.any(mask):
        return float('nan')
    return float(np.mean(values[mask]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default=REPO)
    parser.add_argument('--zoh-config', required=True)
    parser.add_argument('--foh-config', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--tone', type=float, default=125.)
    parser.add_argument('--rc-fc', type=float, default=1000.)
    parser.add_argument('--bw-fc', type=float, default=1000.)
    parser.add_argument('--start', type=float, default=0.01)
    parser.add_argument('--end', type=float, default=0.99)
    parser.add_argument('--nperseg', type=int, default=8192)
    parser.add_argument('-o', '--out', required=True)
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    from scipy import signal

    from examples.kalman_accelerometer import config as cfgmod
    from examples.kalman_accelerometer import data_adapter
    from examples.kalman_accelerometer.kalman import ClosedLoopKalman
    from examples.kalman_accelerometer.compare_priors import pid_acceleration
    from util.baseline_filters import ButterworthFilter, RCFilter

    zoh_config = cfgmod.load_config(args.zoh_config)
    foh_config = cfgmod.load_config(args.foh_config)
    zoh_config.data_path = args.data
    foh_config.data_path = args.data
    data = data_adapter.load_data(zoh_config)

    zoh = ClosedLoopKalman.initialize(zoh_config).run(data.u)
    foh = ClosedLoopKalman.initialize(foh_config).run(data.u)
    a_pid, _ = pid_acceleration(zoh_config, data.u)
    rc = RCFilter(fs=zoh_config.fs, fc=args.rc_fc).process_array(a_pid)
    bw = ButterworthFilter(fs=zoh_config.fs, fc=args.bw_fc).process_array(a_pid)

    estimates = {
        'ZOH': (np.asarray(zoh['acceleration']), zoh),
        'FOH': (np.asarray(foh['acceleration']), foh),
        'RC': (np.asarray(rc), None),
        'Butterworth': (np.asarray(bw), None),
        'PID raw': (np.asarray(a_pid), None),
    }
    truth = np.asarray(data.a_true)
    mask = (data.t >= args.start) & (data.t <= args.end)
    t = data.t[mask]
    truth_m = truth[mask]
    fs = zoh_config.fs

    omega = 2. * np.pi * args.tone * t
    basis = np.column_stack([np.sin(omega), np.cos(omega), np.ones_like(omega)])
    truth_fit, *_ = np.linalg.lstsq(basis, truth_m, rcond=None)
    truth_amp = float(np.hypot(truth_fit[0], truth_fit[1]))

    frequency, psd_x = signal.welch(truth_m, fs=fs, nperseg=args.nperseg,
                                    noverlap=args.nperseg // 2)

    report = {}
    for label, (estimate, history) in estimates.items():
        y = estimate[mask]
        error = y - truth_m

        coefficients, *_ = np.linalg.lstsq(basis, error, rcond=None)
        error_amp = float(np.hypot(coefficients[0], coefficients[1]))

        _, pxy = signal.csd(truth_m, y, fs=fs, nperseg=args.nperseg,
                            noverlap=args.nperseg // 2)
        h1 = pxy / np.where(psd_x > 0, psd_x, np.nan)
        mag = np.abs(h1)
        phase = np.degrees(np.angle(h1))
        tone_mask = np.abs(frequency - args.tone) <= 2.
        low_mask = (frequency >= 10.) & (frequency <= 100.)
        # the truth is a pure tone, so its PSD away from it is numerically zero
        # and H1 is undefined there; only report the low-band gain when the
        # truth actually has energy in that band
        low_valid = bool(np.mean(psd_x[low_mask]) >
                         1e-12 * np.mean(psd_x[tone_mask]))

        item = {
            'rmse_m_s2': float(np.std(error)),
            'rmse_g': float(np.std(error) / G),
            'coherent_amp_m_s2': error_amp,
            'coherent_phase_deg': float(np.degrees(np.arctan2(
                coefficients[1], coefficients[0]))),
            'coherent_ratio': error_amp / truth_amp if truth_amp else None,
            'gain_at_tone_db': float(20. * np.log10(band_average(frequency, mag, args.tone - 2., args.tone + 2.))),
            'phase_at_tone_deg': float(band_average(frequency, phase, args.tone - 2., args.tone + 2.)),
            'gain_low_db': (float(20. * np.log10(band_average(frequency, mag, 10., 100.)))
                            if low_valid else None),
            'phase_low_deg': (float(band_average(frequency, phase, 10., 100.))
                              if low_valid else None),
        }

        if history is not None:
            nu = np.asarray(history['innovation'])[mask]
            s = np.asarray(history['innovation_cov'])[mask]
            z = nu / np.sqrt(np.where(s > 0, s, np.nan))
            z = z[np.isfinite(z)]
            item['nis'] = float(np.mean(z ** 2))
            item['z_std'] = float(np.std(z))
            item['z_frac_within_2'] = float(np.mean(np.abs(z) <= 2.))
            item['lag1'] = float(np.corrcoef(z[:-1], z[1:])[0, 1]) if z.size > 2 else None
            variance = np.asarray(history['posterior_variance'])[mask]
            state = np.asarray(history['state'])[mask]
            accel_index = 2
            var = variance[:, accel_index]
            ok = var > 0
            nees = (state[ok, accel_index] - truth_m[ok]) ** 2 / var[ok]
            item['nees'] = float(np.mean(nees))
            item['nees_std'] = float(np.std(nees))

        report[label] = item
        print(f'{label:12s} rmse {item["rmse_m_s2"]:.3e} m/s2  '
              f'coh {item["coherent_amp_m_s2"]:.3e}  '
              f'H@tone {item["gain_at_tone_db"]:+.2f} dB / {item["phase_at_tone_deg"]:+.1f} deg',
              flush=True)

    # suppression: band ASD of the outputs
    bands = {'in_band': (10., 100.), 'out_of_band': (2000., 20000.)}
    suppression = {}
    for nperseg in (8192, 16384, 32768):
        suppression[f'nperseg{nperseg}'] = {}
        for label, (estimate, _) in estimates.items():
            y = estimate[mask] / G
            frequency, psd = signal.welch(y, fs=fs, nperseg=nperseg,
                                          noverlap=nperseg // 2)
            entry = {}
            for name, (low, high) in bands.items():
                m = (frequency >= low) & (frequency <= high)
                entry[name] = float(10. * np.log10(np.mean(psd[m])))
            suppression[f'nperseg{nperseg}'][label] = entry

    payload = {
        'data': {'path': args.data, 'samples': int(data.t.size),
                 'window': [args.start, args.end]},
        'fidelity': report,
        'suppression_dbg': suppression,
        'config': {'zoh': args.zoh_config, 'foh': args.foh_config,
                   'sigma_n2_zoh': zoh_config.sigma_n2,
                   'sigma_n2_foh': foh_config.sigma_n2,
                   'q_a': zoh_config.q_a, 'q_j': foh_config.q_j},
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'evaluation.json'), 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps(payload['suppression_dbg'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
