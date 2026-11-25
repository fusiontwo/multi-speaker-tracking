"""Restore the interrupted PCM24 control byte for byte from its official FLACs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', help='verify and cache one recording')
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    root = (base / '.artifacts').resolve()
    experiment = root / 'outputs/diarizen-aishell4'
    assert (experiment / 'interrupted.json').is_file()
    lock = json.loads((base / 'locks/aishell4.json').read_text())
    roster = {Path(r['rfilename']).stem: r for r in lock['files'] if r['rfilename'].endswith('.flac')}
    assert len(roster) == 20
    receipt = root / 'staging/aishell-ffmpeg-control.json'
    live = Path('/dev/shm') / f'speech-aishell-ffmpeg-control-{os.getuid()}'
    live.mkdir(exist_ok=True, mode=0o700)
    binary = Path(shutil.which('ffmpeg')).resolve(strict=True)
    template = ['-nostdin', '-v', 'error', '-i', '{raw}', '-af', 'pan=mono|c0<c0+c1+c2+c3+c4+c5+c6+c7',
                '-c:a', 'flac', '-sample_fmt', 's32', '-bits_per_raw_sample', '24', '{output}']
    with receipt.with_suffix('.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        initial = dict(dataset_revision=lock['sha'], ffmpeg_sha256=digest(binary),
                       command=template, records={})
        manifest = json.loads(receipt.read_text()) if receipt.exists() else initial
        assert all(manifest[k] == initial[k] for k in initial if k != 'records')
        for uid in ([args.only] if args.only else sorted(roster)):
            source = root / 'data/aishell4' / roster[uid]['rfilename']
            path = experiment / (uid + '.flac')
            cached = live / path.name
            expected = roster[uid]['lfs']['sha256']
            assert digest(source) == expected
            rec = manifest['records'].get(uid)
            if path.is_symlink():
                assert path.readlink() == cached and rec is not None
            else:
                assert path.is_file() and path.stat().st_nlink == 1
            target = rec['control_sha256'] if rec else digest(path)
            if not cached.exists():
                with tempfile.TemporaryDirectory(dir=live) as tmp:
                    restored = Path(tmp) / path.name
                    subprocess.run([binary, *[x.format(raw=source, output=restored) for x in template]], check=True)
                    assert digest(restored) == target
                    restored.replace(cached)
            assert digest(cached) == target
            updated = dict(source=roster[uid]['rfilename'], source_sha256=expected,
                           control_sha256=target, bytes=cached.stat().st_size)
            assert rec is None or rec == updated
            manifest['records'][uid] = updated
            pending = receipt.with_suffix('.partial')
            pending.write_text(json.dumps(manifest, indent=2) + '\n')
            pending.replace(receipt)
            if not path.is_symlink():
                assert digest(path) == target
                link = path.with_suffix('.cache-link')
                link.symlink_to(cached)
                link.replace(path)
            print(uid, target, flush=True)


if __name__ == '__main__':
    main()
