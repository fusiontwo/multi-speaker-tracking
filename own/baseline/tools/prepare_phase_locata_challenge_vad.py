"""Project released microphone VAD onto tracking time using the pinned LOCATA organizer's MATLAB loop."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat
import soundfile as sf

from prepare_arraydps_spatial import octave_env


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
revision = '2787cdabf21bc96453c0d4f3c66db9c9c9f40434'
files = {
    'functions/read_ground_truth.m': '056f864c2611763a15871608385588df9305e3e3302821a206d5288f8e3a53ad',
    'utils/elapsed_time.m': 'be58d7ea8155703f6b47fe853eabaf09c7aa1caaa7f519f178d6cee6403e8b10',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare():
    output = root / 'outputs'
    clock_dir = output / 'phase-locata-challenge-clock'
    clock = json.loads((clock_dir / 'recordings.json').read_bytes())
    dirs = [output / 'phase-locata-tracked', output / 'phase-locata-tracked-independent']
    checks = {}
    for mask, filename in [('audio_center', 'single-active-centroid-clock-diagnostic.json'),
                           ('organizer_tracker_vad', 'single-active-centroid-clock-challenge-vad-diagnostic.json')]:
        paths = [d / filename for d in dirs]
        assert not paths[0].samefile(paths[1]) and sha(paths[0]) == sha(paths[1])
        score = json.loads(paths[0].read_bytes())
        assert {r['source'] for r in score['per_recording']} == clock.keys() and len(clock) == 31
        checks[mask] = dict(score_sha256=sha(paths[0]), per_split=score['per_split'],
                            equal_split_average=score['equal_split_average'])
    changed = []
    for row in score['per_recording']:
        projection = clock[row['source']]
        assert row['tracking_samples_sha256'] == projection['mapping_sha256']
        if row['changed_source_activity_centers']:
            changed.append(dict(source=row['source'], centers=row['changed_source_activity_centers'],
                                selection_changes=row['changed_single_active_selection']))
    run_proof = base / 'evidence/inputs/phase-static-tracked-geometry.json'
    result = dict(toolkit_revision=revision, source_files=files, mask_index_sha256=sha(clock_dir / 'recordings.json'),
                  raw_run_proof_sha256=sha(run_proof), recorded_files=len(clock),
                  valid_tracker_timestamps=sum(r['tracked_frames'] for r in clock.values()),
                  scores=checks, changed=changed, scope='Activity-clock control on the same independently generated posteriors. '
                  'The PhaseCoder paper does not identify the exact 30 recordings or speech detector.')
    dest = base / 'evidence/inputs/phase-locata-challenge-vad-control.json'
    dest.write_text(json.dumps(result, indent=2) + '\n')
    print(len(clock), changed, checks['organizer_tracker_vad']['equal_split_average'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--compare', action='store_true', help='Compare both completed raw runs under both VAD clocks.')
    args = parser.parse_args()
    if args.compare:
        return compare()
    code = root / 'docs/locata-challenge-toolkit' / revision
    for name, expected in files.items():
        path = code / name
        if not path.exists():
            url = f'https://raw.githubusercontent.com/cevers/sap_locata_eval/{revision}/{name}'
            with urlopen(url, timeout=60) as source:
                raw = source.read()
            assert hashlib.sha256(raw).hexdigest() == expected
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(raw)
        assert sha(path) == expected
    matlab = (code / 'functions/read_ground_truth.m').read_text()
    loop = matlab[matlab.index('VAD = zeros('):matlab.index('% Calculate number of active periods')]
    assert 'VAD(cnt) = vad_vector(i-1)' in loop and 'VAD(cnt:end) = vad_vector(end)' in loop
    corpus = root / 'data/locata'
    manifest = corpus / 'manifest.json'
    roster = {r['file']: r['sha256'] for r in json.loads(manifest.read_bytes())}
    audio = sorted(k for k in roster if k.endswith('/audio_array_benchmark2.wav'))
    assert len(audio) == 31
    output = root / 'outputs/phase-locata-challenge-clock'
    output.mkdir(exist_ok=True)
    binary, env, _ = octave_env()
    records = {}
    for name in audio[:1] if args.pilot else audio:
        rel = Path(name).parent
        tag = '-'.join(rel.parts[:3])
        directory = corpus / rel
        npz = output / (tag + '.npz')
        receipt = output / (tag + '.json')
        if receipt.exists():
            old = json.loads(receipt.read_bytes())
            assert old['mapping_sha256'] == sha(npz) and old['source_files'] == files
            assert old['audio'] == name and old['manifest_sha256'] == sha(manifest)
            records[name] = old
            continue
        info = sf.info(corpus / name)
        assert info.samplerate == 48000
        sources = sorted(directory.glob('VAD_benchmark2_*.txt'))
        required = directory / 'required_time.txt'
        inputs = {p.name: sha(p) for p in [required, *sources]}
        assert sources and all(roster[str(rel / n)] == h for n, h in inputs.items())
        times = np.loadtxt(required, skiprows=1)
        valid = np.flatnonzero(times[:, 6] == 1)
        # An identity vector through the original loop returns the exact audio sample
        # selected at every tracker timestamp, for every speaker sharing that clock.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            savemat(work / 'input.mat', dict(clock=times[:, :6].T, mask=times[:, 6], L_audio=float(info.frames)))
            script = ("load('input.mat'); fs=48000; vad_vector=(1:L_audio)';\n"
                      "t_stamps_audio=(0:L_audio-1)/fs; stamps=elapsed_time(clock);\n"
                      "assert(isa(t_stamps_audio,'double') && t_stamps_audio(2)==1/fs);\n"
                      "t_stamps_opti=stamps(find(mask));\n" + loop +
                      "\nsave('-mat7-binary', 'mapping.mat', 'VAD','t_stamps_opti');\n")
            (work / 'project_vad.m').write_text(script)
            subprocess.run([binary / 'bin/octave-cli', '-q', '--no-init-file', '--path', code / 'utils', 'project_vad.m'],
                           check=True, env=env, cwd=work)
            mapping = loadmat(work / 'mapping.mat')
            indices = mapping['VAD'].ravel().astype(np.int64) - 1
            seconds = times[:, 3] * 3600 + times[:, 4] * 60 + times[:, 5]
            elapsed = mapping['t_stamps_opti'].ravel()
            np.testing.assert_allclose(elapsed, (seconds - seconds[0])[valid], atol=0.00002, rtol=0)
            expected = np.clip(elapsed * info.samplerate, 0, info.frames - 1)
            assert np.max(np.abs(indices - expected)) <= 1.00001
        assert len(indices) == len(valid) and np.all(np.diff(indices) >= 0)
        assert np.all((indices >= 0) & (indices < info.frames))
        masks = {}
        for path in sources:
            vad = np.loadtxt(path, skiprows=1, dtype=np.int8)
            assert len(vad) == info.frames and np.isin(vad, [0, 1]).all()
            speaker = path.stem.removeprefix('VAD_benchmark2_')
            masks[speaker] = vad[indices]
        np.savez_compressed(npz, valid_tracker_indices=valid, audio_sample_indices=indices, **masks)
        row = dict(audio=name, mapping_sha256=sha(npz), manifest_sha256=sha(manifest),
                   tracked_frames=len(valid), inputs=inputs, source_files=files, toolkit_commit=revision)
        receipt.write_text(json.dumps(row, indent=2) + '\n')
        records[name] = row
        print(tag, len(valid), flush=True)
    dest = output / ('pilot.json' if args.pilot else 'recordings.json')
    dest.write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
