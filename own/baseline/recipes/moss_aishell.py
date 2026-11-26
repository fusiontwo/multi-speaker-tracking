"""Decode AISHELL-4 from each eight-channel source, preserving hashes and resumable outputs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=args.resume)
python = os.environ.get('MOSS_PYTHON', str(root / 'env/moss/bin/python'))
sources = sorted((root / 'data/aishell4/test/wav').glob('*.flac'))
assert len(sources) == 20

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

with (out / '.decode.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = out / 'preprocessing.sha256'
    known = dict(reversed(s.split(maxsplit=1)) for s in manifest.read_text().splitlines()) if manifest.exists() else {}
    for source in sources:
        name = source.stem
        target = out / (name + '.json')
        wav = out / (name + '.wav')
        receipt = out / (name + '.wav.sha256.json')
        if target.exists():
            result = json.loads(target.read_text())
            digest = known[str(wav)]
            assert result.get('input_sha256', digest) == digest
            assert (sha(wav) if wav.exists() else json.loads(receipt.read_text())['original_sha256']) == digest
            continue
        with tempfile.TemporaryDirectory(dir=os.environ.get('XDG_RUNTIME_DIR'), prefix='moss-pcm-') as tmp:
            audio = wav if wav.exists() else Path(tmp) / wav.name
            cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(source), '-af',
                   'pan=mono|c0< c0+c1+c2+c3+c4+c5+c6+c7', '-c:a', 'pcm_f32le', str(audio)]
            if not audio.exists():
                subprocess.run(cmd, check=True)
            digest = sha(audio)
            if str(wav) in known:
                assert known[str(wav)] == digest
            else:
                with manifest.open('a') as log:
                    log.write(f'{digest}  {wav}\n')
            if audio != wav:
                meta = dict(original=wav.name, original_bytes=audio.stat().st_size, original_sha256=digest,
                            raw_source=str(source), raw_sha256=sha(source), preprocessing=cmd[:-1] + [wav.name])
                if receipt.exists():
                    assert json.loads(receipt.read_text()) == meta
                else:
                    receipt.write_text(json.dumps(meta, indent=2) + '\n')
            with (out / (name + '.log')).open('a') as log:
                subprocess.run(['flock', root / 'large-gpu.lock', sys.executable, base/'recipes/scheduled_gpu.py',
                                python, base / 'recipes/moss.py', audio,
                                target, '--max-new-tokens', '65536'], check=True, stdout=log, stderr=subprocess.STDOUT)
            assert json.loads(target.read_text())['input_sha256'] == digest
