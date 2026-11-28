"""Regenerate the AISHELL-4 lossless mono inputs of the registered `sox -R` runs, accepting a file only if it equals the hashes
recorded at the original conversion.

    <env/diarizen-gpu python> tools/restore_repeatable_mono.py

The mono FLACs of outputs/diarizen-aishell4-soxr (and, through hard links, of the two v2 `-R` runs) are missing, but
`sox -R` is repeatable. For each recording, the conversion of recipes/ami.py is repeated: same decode to 8-channel PCM16, same
SoX binary and flags, same soundfile FLAC encoding. The file is kept only if both the mono WAV SHA-256 and the FLAC SHA-256 equal
the ones the original run wrote into preprocessing.jsonl. The v2 `-R` folders get hard links where their own preprocessing.jsonl
records the same hashes, as their original runs did (--share-identical-mono). Nothing else is written. Receipt:
evidence/inputs/restore-repeatable-mono-20261128.json.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
s80 = root/'outputs/diarizen-aishell4-soxr'
twins = [root/'outputs/diarizen-v2-aishell4-soxr', root/'outputs/diarizen-v2-independent-aishell4-soxr']
rows = [json.loads(l) for l in (s80/'preprocessing.jsonl').read_text().splitlines()]
twin_rows = {t: {r['uri']: r for r in map(json.loads, (t/'preprocessing.jsonl').read_text().splitlines())} for t in twins}
sox = shutil.which('sox') or str(root/'tools/sox/usr/bin/sox')
env = dict(os.environ)
if sox == str(root/'tools/sox/usr/bin/sox'):
    env['LD_LIBRARY_PATH'] = str(root/'tools/sox/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH', '')
receipt = []
for row in rows:
    uri, target = row['uri'], s80/(row['uri']+'.flac')
    raw = root/'data/aishell4/test/wav'/(uri+'.flac')
    assert row['command'] == ['sox', '-R', 'original.wav', '-c', '1', 'mono.wav'] and sha(raw) == row['source_sha256']
    entry = dict(uri=uri, existed=target.exists())
    if not target.exists():
        with tempfile.TemporaryDirectory() as tmp:
            original, mono, flac = Path(tmp)/'original.wav', Path(tmp)/'mono.wav', Path(tmp)/'mono.flac'
            with sf.SoundFile(raw) as src, sf.SoundFile(original, 'w', 16000, 8, subtype='PCM_16') as out:
                for block in src.blocks(blocksize=65536, dtype='int16'):
                    out.write(block)
            subprocess.run([sox, '-R', str(original), '-c', '1', str(mono)], env=env, check=True)
            entry['mono_wav_equal'] = sha(mono) == row['mono_wav_sha256']
            with sf.SoundFile(mono) as src, sf.SoundFile(flac, 'w', 16000, 1, subtype='PCM_16') as out:
                for block in src.blocks(blocksize=65536, dtype='int16'):
                    out.write(block)
            entry['lossless_equal'] = sha(flac) == row['lossless_sha256']
            if entry['mono_wav_equal'] and entry['lossless_equal']:
                shutil.move(str(flac), target)
    entry['restored'] = target.exists() and sha(target) == row['lossless_sha256']
    for t in twins:
        twin, other = t/(uri+'.flac'), twin_rows[t].get(uri)
        if entry['restored'] and other and other['mono_wav_sha256'] == row['mono_wav_sha256'] and other['lossless_sha256'] == row['lossless_sha256'] and not twin.exists():
            os.link(target, twin)
        entry[t.name] = twin.exists() and other is not None and sha(twin) == other['lossless_sha256']
    receipt.append(entry)
    print(json.dumps(entry), flush=True)
(base/'evidence/inputs/restore-repeatable-mono-20261128.json').write_text(json.dumps(dict(
    folders=[str(s80)]+[str(t) for t in twins], sox=sox, rows=receipt,
    restored=sum(e['restored'] for e in receipt), total=len(receipt),
    tool_sha256=sha(__file__)), indent=1)+'\n')
print('restored', sum(e['restored'] for e in receipt), '/', len(receipt))
