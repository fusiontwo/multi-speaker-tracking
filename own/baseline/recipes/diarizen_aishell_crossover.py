"""Trace two official SoX renders of one AISHELL-4 recording through a single frozen model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import toml
import torch
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications


parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--model', choices=('diarizen','diarizen-v2'), default='diarizen')
parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
parser.add_argument('--primary-only', action='store_true', help='cross the first render into the independent runtime')
args = parser.parse_args()
assert torch.cuda.is_available() == (args.device == 'cuda')
base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
uid = 'L_R004S02C01'
args.output.mkdir(parents=True, exist_ok=False)
reference = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm'
ref = args.output / 'reference.rttm'
ref.write_text(''.join(line for line in reference.read_text().splitlines(keepends=True) if line.split()[1] == uid))
assert len({line.split()[7] for line in ref.read_text().splitlines()}) == 7


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture(name, array):
    array = np.asarray(array)
    np.savez_compressed(folder / (name + '.npz'), data=array)


class ObservedPipeline(DiariZenPipeline):
    def get_segmentations(self, *a, **kw):
        output = super().get_segmentations(*a, **kw)
        capture('segmentation', output.data)
        return output

    def get_embeddings(self, file, segmentations, **kw):
        capture('filtered_segmentation', segmentations.data)
        output = super().get_embeddings(file, segmentations, **kw)
        capture('embeddings', output)
        return output

    def reconstruct(self, segmentations, hard_clusters, count):
        capture('hard_clusters', hard_clusters)
        capture('speaker_count', count.data)
        output = super().reconstruct(segmentations, hard_clusters, count)
        capture('discrete_diarization', output[0].data)
        return output


checkpoint = root/'models'/args.model
cfg = toml.load(checkpoint/'config.toml')
cfg['inference']['args']['batch_size'] = 4
torch.set_num_threads(2)
with torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion]):
    model = ObservedPipeline(checkpoint, str(root/'models/embedding/pytorch_model.bin'), config_parse=cfg)
reports = []
inputs = [('primary', args.model+'-aishell4-sox'), ('repeat', args.model+'-independent-aishell4')]
if args.primary_only:
    inputs = inputs[:1]
for role, name in inputs:
    original = root/'outputs'/name
    info = next(r for r in map(json.loads, (original/'preprocessing.jsonl').read_text().splitlines()) if r['uri'] == uid)
    audio = original / (uid + '.flac')
    assert digest(audio) == info['lossless_sha256']
    folder = args.output/role
    folder.mkdir()
    result = model(str(audio))
    result.uri = uid
    hyp = folder/(uid + '.rttm')
    with hyp.open('w') as stream:
        result.write_rttm(stream)
    score = folder/'dscore.txt'
    scorer = root/'src/diarizen/dscore/score.py'
    with score.open('w') as stream:
        subprocess.run([sys.executable, scorer, '-r', ref, '-s', hyp, '--collar', '0', '--n_digits', '15'],
                       stdout=stream, check=True)
    der = re.search(r'^\*+ OVERALL \*+\s+([\d.]+)', score.read_text(), re.M)
    raw_hyp = original/(uid + '.rttm')
    reports.append(dict(input=role, waveform_sha256=info['lossless_sha256'], raw_sha256=info['source_sha256'],
                        raw_run_hypothesis_sha256=digest(raw_hyp), crossover_hypothesis_sha256=digest(hyp),
                        speaker_count=len(result.labels()), DER=float(der[1])))
assert len({r['raw_sha256'] for r in reports}) == 1
stages = []
paired_stages = sorted((args.output/'primary').glob('*.npz')) if len(reports) == 2 else []
for left in paired_stages:
    right = args.output/'repeat'/left.name
    with np.load(left) as p, np.load(right) as q:
        x, y = p['data'], q['data']
    row = dict(name=left.stem, shapes=[list(v.shape) for v in (x, y)], archive_sha256=[digest(left), digest(right)])
    if x.shape == y.shape:
        finite = np.isfinite(x) & np.isfinite(y)
        row.update(changed=int(((x != y) & ~(np.isnan(x) & np.isnan(y))).sum()),
                   max_finite_difference=float(abs(x[finite].astype(float)-y[finite].astype(float)).max()) if finite.any() else None)
    stages.append(row)
report = dict(uid=uid, reference_speakers=7, device=args.device, python=sys.executable,
              reference_sha256=digest(ref), reports=reports, stages=stages)
if args.primary_only:
    other = root/'outputs'/(args.model+'-independent-aishell4')/(uid+'.rttm')
    report['independent_run_on_second_render_rttm_sha256'] = digest(other)
    if args.model=='diarizen':
        report['independent_gpu_on_second_render_rttm_sha256'] = digest(other)
if args.model!='diarizen':
    report['model']=args.model
    report['checkpoint_revision']=json.loads((base/'locks/hub.json').read_bytes())[args.model]['revision']
(args.output/'recordings.json').write_text(json.dumps(report, indent=2) + '\n')
print(reports, flush=True)
