"""Repeat hardware verification with recorded, temporarily normalized playback mixers."""
import argparse
import json
from pathlib import Path
import re
import signal as os_signal
import subprocess
import numpy as np
import soundfile as sf
from scipy import signal
from .common import SR, dump
from .hardware_experiment import run as hardware_run


def mixer(card, control, values=None):
    command = ['amixer', '-c', str(card), 'cget' if values is None else 'cset', 'name='+control]
    if values is not None:
        command.append(values)
    output = subprocess.check_output(command, text=True)
    return re.search(r': values=(.*)', output).group(1).strip()


def matched_gate(out):
    """Independent recorded-transfer matched filter; absent codes calibrate the null."""
    gate = json.loads((out/'overlapping_gate.json').read_text())
    y, fs = sf.read(gate['raw'], dtype='float32', always_2d=True)
    if fs != SR:
        raise ValueError('Unexpected capture rate')
    rows = []
    times = [3., 13., 23., 33.]
    for i, original in enumerate(gate['rows']):
        h = np.load(out/f'device_{i:02d}_rir.npz')['responses'][:2].mean(axis=0)
        source, sr = sf.read(out/f'overlap_code_{i:02d}.wav', dtype='float32', always_2d=True)
        dry = signal.resample_poly(source[3*sr:3*sr+sr//2, 0], 1, 3)
        predictions = np.stack([signal.fftconvolve(dry, h[:, ch]) for ch in range(16)], axis=1)
        channel = int(np.argmax(np.sum(predictions**2, axis=0)))
        expected = predictions[:, channel]
        def correlation(template):
            corr = abs(signal.fftconvolve(y[:, channel], template[::-1], mode='valid'))
            energy = signal.fftconvolve(y[:, channel]**2, np.ones(len(template)), mode='valid')
            return corr / np.sqrt(np.maximum(energy, 1e-20)*max(np.sum(template**2), 1e-20))
        cc = correlation(expected)
        # Unplayed codes use the same duration, spectrum, measured channel, and search windows.
        null_maxima = []
        for control in range(20):
            rng = np.random.default_rng(2026111600 + i*100 + control)
            noise = signal.sosfilt(signal.butter(4, [600, 5500], fs=sr, btype='bandpass', output='sos'), rng.normal(size=sr//2))
            noise *= signal.windows.tukey(len(noise), .2)
            absent = signal.fftconvolve(signal.resample_poly(noise, 1, 3), h[:, channel])
            null_cc = correlation(absent)
            null_maxima.extend(float(np.max(null_cc[round((t-.2)*fs):round((t+2)*fs)])) for t in times)
        threshold = max(.10, 1.25*max(null_maxima))
        arrivals, qualities = [], []
        for t in times:
            lo, hi = round((t-.2)*fs), round((t+2)*fs)
            at = lo + int(np.argmax(cc[lo:hi]))
            arrivals.append(at/fs)
            qualities.append(float(cc[at]))
        slope, offset = np.polyfit(times[:3], arrivals[:3], 1)
        residual = float(arrivals[3] - (slope*times[3]+offset))
        rows.append(dict(device_index=i, matched_channel=channel, arrival_seconds=arrivals,
            normalized_correlation=qualities, threshold=threshold, absent_code_window_maxima=null_maxima,
            heldout_timing_residual_seconds=residual, clock_drift_ppm=float((slope-1)*1e6),
            playback_returncode=original['playback']['returncode'],
            accepted=bool(min(qualities)>threshold and abs(residual)<.004 and original['playback']['returncode']==0)))
    sequential = json.loads((out/'sequential_summary.json').read_text())
    duplicates=[[a,b] for a in range(16) for b in range(a+1,16) if np.array_equal(y[:,a],y[:,b])]
    clipping=np.mean(abs(y)>=.999,axis=0)
    pcm_valid=bool(y.shape[1]==16 and np.all(np.sqrt(np.mean(y*y,axis=0))>1e-7) and np.max(clipping)<.001 and not duplicates)
    passed = all(r['accepted'] for r in rows) and sequential['accepted']==10 and pcm_valid
    dump(out/'matched_overlap_gate.json', dict(rows=rows, all_ten_code_arrivals=all(r['accepted'] for r in rows),
        raw=gate['raw'], threshold_rule='max(0.10, 1.25 x maximum of 80 searched-window peaks from 20 unplayed codes per device)',
        template='First two independent sequential sweeps estimate transfer; device-specific noise probe convolved through transfer; highest predicted-energy microphone chosen without test output',
        clock_validation='First three probe arrivals fit; fourth repetition held out',
        caveat='Finite empirical negative controls, not a calibrated false-alarm probability; no physical speaker-number mapping'))
    dump(out/'physical_gate_v2.json', dict(all_ten_outputs_verified=passed,
        simultaneous_probe_outputs_accepted=sum(r['accepted'] for r in rows),
        sequential_outputs_accepted=sequential['accepted'], expected=10,
        pcm_valid=pcm_valid,clipping_fraction=clipping.tolist(),identical_channel_pairs=duplicates,
        valid_10speaker_ground_truth=False, geometry_verified=False,
        reason='Matched-probe output validation only; not a ten-speaker speech experiment',
        original_fixed_template_gate='physical_gate.json', independent_matched_gate='matched_overlap_gate.json'))


def run(args):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(Path(args.previous_enumeration).read_text())
    saved = []
    for sink in baseline:
        card = sink['properties']['alsa.card']
        for control in ['PCM Playback Volume', 'PCM Playback Switch']:
            saved.append(dict(card=card, control=control, values=mixer(card, control)))
    dump(out/'playback_mixer_backup.json', saved)
    previous_handler=os_signal.getsignal(os_signal.SIGTERM)
    def terminate(signum,frame):
        raise InterruptedError('Hardware recheck terminated; restore saved mixers')
    os_signal.signal(os_signal.SIGTERM,terminate)
    try:
        for sink in baseline:
            subprocess.run(['amixer', '-c', str(sink['properties']['alsa.card']), 'sset', 'PCM', '25%', 'unmute'], check=True, capture_output=True)
        dump(out/'playback_mixer_during.json', [dict(r, values=mixer(r['card'], r['control'])) for r in saved])
        args.source_peak = .10
        args.overlap_peak = .06
        args.mixer_note='Capture settings restored by recorder; playback temporarily set to 25% and unmuted, saved controls restored by wrapper finally'
        hardware_run(args)
    finally:
        restored = []
        for r in saved:
            try:
                actual = mixer(r['card'], r['control'], r['values'])
                restored.append(dict(r, restored_values=actual, restored=actual==r['values']))
            except Exception as error:
                restored.append(dict(r,restored=False,error=repr(error)))
        dump(out/'playback_mixer_restored.json', restored)
        os_signal.signal(os_signal.SIGTERM,previous_handler)
        if not all(r['restored'] for r in restored):
            raise RuntimeError('Playback mixer restoration mismatch')
    matched_gate(out)
    dump(out/'completion.json', dict(status='completed', note='Validation execution complete; inspect physical_gate_v2.json for actual pass/fail'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--previous-enumeration', required=True)
    run(p.parse_args())
