"""Restore the six multichannel source WAVs identified by the publisher's demo checksums."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
repo = root / 'src/spatex'
manifest = repo / 'docs/demo/manifest.json'
demo = json.loads(manifest.read_text())
out = root / 'data/spatex-author-scenes'
out.mkdir(exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument('--reassembled', type=Path, default=root / 'outputs/spatex-author-scenes')
args = parser.parse_args()

def chunk(tag, body):
    return tag + struct.pack('<I', len(body)) + body + bytes(len(body) % 2)

def wav_chunks(data):
    assert data[:4] == b'RIFF' and len(data) == struct.unpack_from('<I', data, 4)[0] + 8 and data[8:12] == b'WAVE'
    chunks = {}
    offset = 12
    while offset < len(data):
        tag, length = struct.unpack_from('<4sI', data, offset)
        assert tag not in chunks
        chunks[tag] = data[offset + 8:offset + 8 + length]
        offset += 8 + length + length % 2
    assert offset == len(data)
    return chunks

rows = []
for scene in demo['scenes']:
    assert scene['playback_gain'] == 1 and scene['duration'] == 6
    for role in ('mixture', 'target'):
        path = args.reassembled / scene['id'] / ('published-' + role + '.wav')
        current = path.read_bytes()
        chunks = wav_chunks(current)
        assert chunks[b'LIST'] == b'INFO' + chunk(b'ISFT', b'Lavf60.16.100\0')
        info = chunk(b'LIST', b'INFO' + chunk(b'ISFT', b'Lavf58.29.100\0'))
        original = chunk(b'RIFF', b'WAVE' + chunk(b'fmt ', chunks[b'fmt ']) + info + chunk(b'data', chunks[b'data']))
        expected = scene['source_hashes'][role]
        assert hashlib.sha256(original).hexdigest() == expected
        dest = out / (scene['id'] + '-' + role + '.wav')
        if not dest.exists():
            dest.write_bytes(original)
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == expected
        rows.append(dict(scene=scene['id'], source_scene=scene['source_scene'], role=role, file=dest.name,
                         wav_sha256=expected, released_channels=scene['microphones'],
                         previous_container_sha256=hashlib.sha256(current).hexdigest(),
                         pcm_sha256=hashlib.sha256(chunks[b'data']).hexdigest()))

original_commit = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
historical = {}
for file in ('docs/REPRODUCIBILITY.md', 'docs/VALIDATION.md', 'docs/experiment_index.json',
             'src/training/build_testsets.py', 'src/training/dataset.py'):
    content = subprocess.check_output(['git', '-C', str(repo), 'show', original_commit + ':' + file])
    historical[file] = hashlib.sha256(content).hexdigest()
    if file.endswith('.py'):
        assert content == (repo / file).read_bytes()
receipt = dict(official_demo_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               old_writer='Lavf58.29.100', local_writer='Lavf60.16.100', recordings=rows,
               historical_commit=original_commit, historical_file_sha256=historical)
(base / 'evidence/inputs/spatex-author-wav.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(len(rows), 'publisher WAV checksums matched')
