"""Create the complete MERL test split in resumable shards and verify lossless PCM storage."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
DATA = (BASE / '.artifacts/data/arraydps').resolve()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(generated, row, destination, speakers):
    out = destination / f"{row['index']:04d}"
    if (out / 'manifest.json').is_file():
        old = json.loads((out / 'manifest.json').read_text())
        assert old['id'] == row['id'] and old['original_sha256'] == row['original_sha256']
        return
    out.mkdir(exist_ok=True)
    files = {}
    for role, source in row['files'].items():
        wav = generated / source['file']
        assert checksum(wav) == source['sha256']
        data, rate = sf.read(wav, dtype='int16', always_2d=True)
        assert (len(data), data.shape[1], rate) == (source['frames'], 8, 8000)
        # Every tracked ad-hoc array uses at most the first four microphones; references use mic 1.
        pcm = data[:, :4] if role == 'mix' else data[:, :1]
        flac = out / (role + '.flac')
        sf.write(flac, pcm, rate, subtype='PCM_16')
        readback, rr = sf.read(flac, dtype='int16', always_2d=True)
        assert rr == rate and np.array_equal(readback, pcm)
        files[role] = dict(file=flac.name, sha256=checksum(flac), pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                           original_eight_channel_wav_sha256=source['sha256'], channels=pcm.shape[1], frames=len(pcm))
    record = dict(index=row['index'], id=row['id'], rir_index=row['rir_index'], speakers=speakers, original_sha256=row['original_sha256'], files=files)
    tmp = out / 'manifest.partial'
    tmp.write_text(json.dumps(record, indent=2) + '\n')
    tmp.replace(out / 'manifest.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speakers', type=int, choices=(2, 3), required=True)
    parser.add_argument('--shard', type=int, default=16)
    parser.add_argument('--reuse', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    assert args.shard > 0
    dest = DATA / f'merl-{args.speakers}mix-test'
    if not dest.exists():
        dest.symlink_to(tempfile.mkdtemp(prefix=f'official-merl-{args.speakers}mix-', dir=os.environ['XDG_RUNTIME_DIR']))
    with (dest / 'generation.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for pilot in args.reuse:
            manifest = json.loads((pilot / 'manifest.json').read_text())
            assert manifest['speakers'] == args.speakers and manifest['filter'] == 'MATLAB documented Kaiser'
            for row in manifest['records']:
                pack(pilot, row, dest, args.speakers)
        i = 0
        while i < 3000:
            if (dest / f'{i:04d}/manifest.json').is_file():
                i += 1
                continue
            end = i + 1
            while end < min(i + args.shard, 3000) and not (dest / f'{end:04d}/manifest.json').is_file():
                end += 1
            with tempfile.TemporaryDirectory(dir=os.environ['XDG_RUNTIME_DIR'], prefix='merl-pack-') as tmp:
                generated = Path(tmp) / 'generated'
                subprocess.run([sys.executable, str(BASE / 'tools/prepare_arraydps_spatial.py'),
                                '--speakers', str(args.speakers), '--start', str(i), '--count', str(end-i),
                                '--output', str(generated)], check=True)
                manifest = json.loads((generated / 'manifest.json').read_text())
                assert [r['index'] for r in manifest['records']] == list(range(i, end))
                for row in manifest['records']:
                    pack(generated, row, dest, args.speakers)
            print('completed', i, end, flush=True)
            i = end
        records = []
        for i in range(3000):
            d = dest / f'{i:04d}'
            row = json.loads((d / 'manifest.json').read_text())
            assert row['index'] == i and row['rir_index'] == 25001+i
            assert len(row['files']) == args.speakers+1
            assert all(checksum(d / v['file']) == v['sha256'] for v in row['files'].values())
            records.append(row)
        assert len({r['id'] for r in records}) == 3000
        temporary = dest / 'manifest.partial'
        temporary.write_text(json.dumps(records) + '\n')
        temporary.replace(dest / 'manifest.json')


if __name__ == '__main__':
    main()
