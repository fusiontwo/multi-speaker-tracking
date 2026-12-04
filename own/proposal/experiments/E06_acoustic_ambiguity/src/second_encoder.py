"""Test whether short-turn errors persist with the locally archived WeSpeaker encoder."""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[3]
assets = root.parent / 'baseline/.artifacts'
vendor = assets / 'src/diarizen/pyannote-audio'
sys.path[:0] = [str(root), str(vendor)]
import torch
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.audio.pipelines.speaker_verification import PyannoteAudioPretrainedSpeakerEmbedding
from common.data_adapters.audio_features import load, np, unit

rid = os.environ.get('OVERNIGHT_RUN_ID', '20261203T233924KST')
dest = Path(__file__).resolve().parents[1] / 'results' / rid / 'wespeaker'
dest.mkdir(exist_ok=True)
checkpoint = assets / 'models/embedding/pytorch_model.bin'
torch.set_num_threads(1)
torch.manual_seed(20261203)
with torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion]):
    model = PyannoteAudioPretrainedSpeakerEmbedding(str(checkpoint), device=torch.device('cpu'))

def manifest(name):
    with (root / 'manifests/V' / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))

def embedding(row):
    waveform = load([root / 'data' / row['channel']], row['start_time'], row['end_time'])[:, 0]
    waveform = torch.tensor(waveform).reshape(1, 1, -1)
    try:
        vec = model(waveform).ravel()
    except (ValueError, RuntimeError, AssertionError) as exc:
        return None, str(exc)
    if not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-12:
        return None, 'non-finite or zero vector'
    return unit(vec), ''

def put(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)

refs = manifest('enrollment')
targets = manifest('evaluation')
assert all('speaker' not in r for r in targets)
for meeting in sorted({r['meeting_id'] for r in targets}):
    output = dest / (meeting + '.json')
    if output.exists():
        continue
    profiles = defaultdict(list)
    ref_errors = []
    for r in (row for row in refs if row['meeting_id'] == meeting):
        vec, error = embedding(r)
        if error:
            ref_errors.append([r['utterance_id'], error])
        else:
            profiles[r['speaker']].append(vec)
    centroids = {s: unit(np.mean(v, axis=0)) for s, v in sorted(profiles.items())}
    records = []
    for row in (r for r in targets if r['meeting_id'] == meeting):
        vec, error = embedding(row)
        scores = {}
        if ref_errors:
            error = 'incomplete registered profile'
        if not error:
            scores = {s: float(vec @ c) for s, c in centroids.items()}
        records.append(dict(utterance_id=row['utterance_id'], prediction=max(scores, key=scores.get) if scores else '',
                            scores=scores, error=error))
    put(output, dict(meeting_id=meeting, ref_failures=ref_errors, records=records))
with checkpoint.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
put(dest / 'receipt.json', dict(model='pyannote/wespeaker-voxceleb-resnet34-LM', checkpoint=str(checkpoint),
                               checkpoint_sha256=digest, meetings=len({r['meeting_id'] for r in targets}),
                               samples=len(targets), rule='unmodified native waveform, ch0, cosine to mean unit reference vectors; invalid counted as wrong'))
