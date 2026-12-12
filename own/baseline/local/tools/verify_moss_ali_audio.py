"""Compare the released MOSS audio reader to each stored AliMeeting far-array mean."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
from moss_transcribe_diarize import inference_utils


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
folder = root / 'data/alimeeting'
metadata = folder / 'moss-far-mean.jsonl'
rows = [json.loads(line) for line in metadata.read_text().splitlines()]
assert len(rows) == len({row['file_name'] for row in rows}) == 20
revision = json.loads((base / 'locks/sources.json').read_bytes())['moss']['commit']
module = Path(inference_utils.__file__)
source = subprocess.check_output(['git', '-C', root / 'src/moss', 'show',
                                  revision + ':moss_transcribe_diarize/inference_utils.py'])
assert module.read_bytes() == source
report = dict(source_commit=revision, reader_sha256=hashlib.sha256(source).hexdigest(),
              python=sys.executable, transformers=importlib.metadata.version('transformers'),
              reference_metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(), recordings={})
for row in rows:
    name = row['file_name']
    audio = folder / 'far_mean' / name
    with audio.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256']
    loaded = inference_utils.load_audio_item(str(audio), 16000)
    assert loaded.shape == (row['frames'],) and loaded.dtype == np.float32
    integer_hash, signal_hash = hashlib.sha256(), hashlib.sha256()
    offset = changed = 0
    maximum = 0.0
    with sf.SoundFile(audio) as reference:
        assert (reference.channels, reference.samplerate, reference.subtype) == (1, 16000, 'PCM_24')
        for block in reference.blocks(blocksize=1 << 18, dtype='int32'):
            integer_hash.update(block.astype('<i4', copy=False).tobytes())
            signal = loaded[offset:offset + len(block)]
            delta = np.abs(signal - block.astype(np.float32) * (2.0 ** -31))
            assert np.isfinite(delta).all()
            changed += int(np.count_nonzero(delta))
            maximum = max(maximum, float(delta.max()))
            signal_hash.update(signal.astype('<f4', copy=False).tobytes())
            offset += len(block)
    assert offset == len(loaded)
    report['recordings'][name] = dict(frames=offset, flac_sha256=row['sha256'], mean_i32le_sha256=integer_hash.hexdigest(),
                                      reader_float32le_sha256=signal_hash.hexdigest(), changed_samples=changed,
                                      max_absolute_error=maximum)
    print(name, offset, changed, maximum, flush=True)
report['frames'] = sum(item['frames'] for item in report['recordings'].values())
report['changed_samples'] = sum(item['changed_samples'] for item in report['recordings'].values())
dest = base / 'evidence/inputs/moss-alimeeting-reader.json'
pending = dest.with_suffix('.pending')
pending.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
pending.replace(dest)
