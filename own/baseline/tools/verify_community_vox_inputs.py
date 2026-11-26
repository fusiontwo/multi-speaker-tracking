"""Compare the release decoder on both VoxConverse encodings against original PCM."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pyannote.audio import Audio
from pyannote.core import Segment
import soundfile as sf


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
dataset = root/'data/voxconverse'
originals = json.loads((base/'evidence/inputs/voxconverse-original-pcm.json').read_bytes())['recordings']
restored = json.loads((dataset/'published-wav/verified.json').read_bytes())
assert restored['recordings'] == len(originals) == 232
assert restored['files'] == {uid:r['original_wav_sha256'] for uid,r in originals.items()}
decoder = Audio(sample_rate=16000, mono='downmix')
rows = {}
for uid, recording in sorted(originals.items()):
    wav = dataset/'published-wav'/(uid+'.wav')
    flac = dataset/'audio'/(uid+'.flac')
    excerpts = []
    with sf.SoundFile(wav) as source:
        assert source.frames == recording['frames'] and source.channels == 1 and source.samplerate == 16000
        for start in (0, source.frames//2, source.frames-16000):
            source.seek(start)
            pcm = source.read(16000, dtype='float32')
            segment = Segment(start/16000, (start+16000)/16000)
            errors = {}
            for path in (wav,flac):
                decoded, rate = decoder.crop(str(path), segment)
                assert decoded.shape == (1,16000) and rate == 16000
                errors[path.suffix] = int(np.count_nonzero(decoded.numpy()[0] != pcm))
            excerpts.append(dict(start_frame=start, reference_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                                 differing_samples=errors))
    rows[uid] = excerpts
counts = {ext:sum(r['differing_samples'][ext] for excerpts in rows.values() for r in excerpts) for ext in ('.wav','.flac')}
result = dict(python=sys.executable, recordings=len(rows), selected_samples_per_encoding=3*16000*len(rows),
              different_samples_from_original=counts, excerpts=rows)
pilot = root/'outputs/community-vox-publisher-wav-pilot'
if (pilot/'score.json').is_file():
    protocol = json.loads((pilot/'protocol.json').read_bytes())
    assert protocol['pilot'] and protocol['records'] == 1 and protocol['mode'] == 'voxconverse'
    record, = json.loads((pilot/'recordings.json').read_bytes())
    uid = record['uri']
    assert record['input_sha256'] == restored['files'][uid] and Path(record['source']) == dataset/'published-wav'/(uid+'.wav')
    score = json.loads((pilot/'score.json').read_bytes())
    detail = pilot/'native-details'/(uid+'.json')
    assert hashlib.sha256(detail.read_bytes()).hexdigest() == record['unrounded_annotation_and_score_sha256']
    assert hashlib.sha256((pilot/record['observation_file']).read_bytes()).hexdigest() == record['output_sha256']
    assert hashlib.sha256((pilot/score['official_csv']).read_bytes()).hexdigest() == score['csv_sha256']
    components = json.loads(detail.read_bytes())['components']
    assert abs(100 * components['diarization error rate'] - score['DER_percent']) < 1e-9
    result['raw_pilot'] = dict(recording=record, protocol=protocol, official_score=score, components=components)
target = base/'evidence/inputs/community-vox-publisher-decoding.json'
pending = target.with_suffix('.pending')
pending.write_text(json.dumps(result,indent=2)+'\n')
pending.replace(target)
print(result['recordings'], result['selected_samples_per_encoding'], counts, flush=True)
