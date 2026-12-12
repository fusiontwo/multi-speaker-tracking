"""Test the retrieved source IDs in the unused 2.2–3.6 kHz band of each published microphone."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'
rate = 8000
band = signal.butter(6, [2200, 3600], btype='bandpass', fs=rate, output='sos')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlate(source, target, offset, start, end):
    lo = max(start, -offset)
    hi = min(end, len(source) - offset)
    if hi <= lo:
        return 0.0
    x = source[lo + offset:hi + offset]
    y = target[lo:hi]
    norm = np.linalg.norm(x) * np.linalg.norm(target[start:end])
    return float(x @ y / norm) if norm > 1e-12 else 0.0


def validate_candidate(target, candidate, *, source_overlap=False):
    path = root / 'data/libri-verified' / candidate['file']
    assert sha(path) == candidate['sha256']
    source, sr = sf.read(path)
    assert sr == 16000 and source.ndim == 1
    source = signal.sosfilt(band, signal.resample_poly(source, 1, 2))
    # Four milliseconds on either side allows for channel and filter group delays.
    center = 2 * candidate['lag_at_4khz']
    start = max(0, -center+32) if source_overlap else 0
    end = min(len(target), len(source)-center-32) if source_overlap else len(target)
    assert end > start
    rows = []
    for y in target.T:
        mid = (start+end) // 2
        offsets = range(center - 32, center + 33)
        lag = max(offsets, key=lambda offset: abs(correlate(source, y, offset, start, mid)))
        rows.append(dict(lag_at_8khz=lag, first_half=correlate(source, y, lag, start, mid),
                         held_out_second_half=correlate(source, y, lag, mid, end)))
    result = dict(file=candidate['file'], sha256=sha(path), microphones=rows)
    if source_overlap:
        result['input_support_at_8khz'] = [start, mid, end]
    return result


def main():
    search_path = inputs / 'spatex-demo-utterances.json'
    demos = json.loads((inputs / 'spatex-author-wav.json').read_bytes())['recordings']
    selected = json.loads(search_path.read_bytes())['results']
    rows = []
    for entry in selected:
        if entry['role'] != 'published':
            continue
        demo = next(r for r in demos if r['role'] == 'target' and r['scene'] == entry['scene'])
        path = root / 'data/spatex-author-scenes' / demo['file']
        assert sha(path) == demo['wav_sha256'] and demo['previous_container_sha256'] == entry['target_sha256']
        pcm, sr = sf.read(path, dtype='int16', always_2d=True)
        assert sr == rate and hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest() == demo['pcm_sha256']
        target = signal.sosfilt(band, pcm.astype(float), axis=0)
        rows.append(dict(scene=demo['scene'], published_wav_sha256=sha(path), source_scene=demo['source_scene'],
                         retrieved=validate_candidate(target, entry['top_two'][0]),
                         runner_up=validate_candidate(target, entry['top_two'][1]),
                         official_generator_request=validate_candidate(target, entry['requested_match'])))
    assert len(rows) == 3
    result = dict(discovery_sha256=sha(search_path), band_hz=[2200, 3600], sample_rate=rate,
                  delay_fit_seconds=[0, 3], delay_test_seconds=[3, 6], results=rows,
                  scope='Independent spectral band and microphone validation on three original published demo WAV files.')
    out = inputs / 'spatex-demo-source-high-band.json'
    temp = out.with_suffix('.pending')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temp.replace(out)
    for row in rows:
        print(row['scene'], {k:[round(m['held_out_second_half'], 3) for m in row[k]['microphones']]
                             for k in ('retrieved', 'runner_up', 'official_generator_request')})


if __name__ == '__main__':
    main()
