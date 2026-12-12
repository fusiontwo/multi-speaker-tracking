"""Preserve an independent SoX render as a lossless residual against the first render."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

root = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('run', choices=('diarizen-independent-aishell4', 'diarizen-v2-aishell4-sox',
                                    'diarizen-v2-independent-aishell4'))
args = parser.parse_args()
base = root / 'outputs/diarizen-aishell4-sox'
source = root / 'outputs' / args.run
archive = root / 'staging/sox-residuals' / args.run
archive.mkdir(parents=True, exist_ok=True)
live = Path('/dev/shm') / ('official-sox-' + str(os.getuid())) / args.run
live.mkdir(mode=0o700, parents=True, exist_ok=True)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def manifest(folder):
    return {r['uri']: r for line in (folder / 'preprocessing.jsonl').read_text().splitlines()
            if (r := json.loads(line))}

first, second = manifest(base), manifest(source)
assert len(first) == 20 and set(first) == set(second)
with (archive / 'archive.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    report = archive / 'manifest.json'
    records = json.loads(report.read_text()) if report.exists() else {}
    for uid in sorted(second):
        original = source / (uid + '.flac')
        basis = base / original.name
        assert first[uid]['source_sha256'] == second[uid]['source_sha256']
        assert sha(basis) == first[uid]['lossless_sha256'] and not basis.is_symlink()
        expected = second[uid]['lossless_sha256']
        if original.exists():
            assert sha(original) == expected
        cached = live / original.name
        packed = archive / (uid + '.pcm-difference.zst')
        if uid in records:
            prior = records[uid]
            assert prior['sha256'] == expected and prior['packed_sha256'] == sha(packed)
        if not packed.exists():
            with tempfile.TemporaryDirectory(dir=live) as tmp:
                raw = Path(tmp) / 'residual'
                with sf.SoundFile(basis) as a, sf.SoundFile(original) as b, raw.open('wb') as delta:
                    assert (a.frames, a.channels, a.samplerate, a.subtype) == (b.frames, 1, 16000, 'PCM_16')
                    assert b.channels == 1 and b.samplerate == 16000 and b.subtype == 'PCM_16'
                    for left, right in zip(a.blocks(blocksize=65536, dtype='int16'), b.blocks(blocksize=65536, dtype='int16'), strict=True):
                        difference = right.astype('int32') - left
                        assert np.max(np.abs(difference)) <= 2
                        delta.write(difference.astype('int8').tobytes())
                partial = packed.with_suffix('.pending')
                subprocess.run(['zstd', '-q', '-f', '-4', raw, '-o', partial], check=True)
                partial.replace(packed)
        if not cached.exists():
            with tempfile.TemporaryDirectory(dir=live) as tmp:
                restored = Path(tmp) / original.name
                with sf.SoundFile(basis) as audio, sf.SoundFile(restored, 'w', 16000, 1, subtype='PCM_16') as actual, \
                     subprocess.Popen(['zstd', '-dqc', '--', packed], stdout=subprocess.PIPE) as decode:
                    for left in audio.blocks(blocksize=65536, dtype='int16'):
                        delta = np.frombuffer(decode.stdout.read(len(left)), dtype='int8')
                        assert len(delta) == len(left)
                        actual.write((left.astype('int32') + delta).astype('int16'))
                    assert not decode.stdout.read(1) and decode.wait() == 0
                assert sha(restored) == expected
                restored.replace(cached)
        assert sha(cached) == expected
        records[uid] = dict(output=str(original.relative_to(root)), bytes=cached.stat().st_size, sha256=expected,
                            reference=str(basis.relative_to(root)), reference_sha256=first[uid]['lossless_sha256'],
                            packed=str(packed.relative_to(root)), packed_sha256=sha(packed), packed_bytes=packed.stat().st_size,
                            libsndfile=sf.__libsndfile_version__)
        receipt = archive / 'manifest.partial'
        receipt.write_text(json.dumps(records, indent=2) + '\n')
        receipt.replace(report)
        if not original.is_symlink():
            link = original.with_suffix('.cache-link')
            link.symlink_to(cached)
            link.replace(original)
        assert original.resolve() == cached and sha(original) == expected
    print(len(records), sum(r['bytes'] - r['packed_bytes'] for r in records.values()), 'durable bytes saved', flush=True)
