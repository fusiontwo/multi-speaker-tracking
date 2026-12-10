"""Test PESQ speech detection on the two failed source pairs and their identical-signal controls."""
import json
from pathlib import Path
import sys

import numpy as np
from pesq import NoUtterancesError, pesq

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base/'recipes'))
from arraydps_spatial_score import ROOT, audio, digest


def measure(reference, estimate):
    try:
        return dict(value=float(pesq(8000, reference, estimate, 'nb')))
    except NoUtterancesError as error:
        return dict(value=None, error=type(error).__name__, reason=str(error))


def signal_stats(signal):
    return dict(samples=len(signal), nonzero=int(np.count_nonzero(signal)), rms=float(np.sqrt(np.mean(signal**2))),
                peak=float(np.max(np.abs(signal))))


corpus = ROOT/'data/arraydps/merl-3mix-test'
scores = ROOT/'outputs/arraydps-3mix-mixture'
summary = json.loads((scores/'summary.json').read_text())
assert summary['files']==3000 and summary['PESQ']['mean'] is None
rows = []
for error in summary['PESQ']['missing']:
    index, speaker = error['index'], error['source']
    folder = corpus/f'{index:04d}'
    manifest = json.loads((folder/'manifest.json').read_text())
    score = json.loads((scores/f'{index:04d}.json').read_text())
    assert score['input_manifest_sha256']==digest(folder/'manifest.json')
    assert score['trials'][0]['per_source']['PESQ'][speaker-1] is None
    ref = audio(folder, manifest['files'][f's{speaker}'])
    mix = audio(folder, manifest['files']['mix'])
    pair = measure(ref, mix)
    assert pair['value'] is None and pair['error']==error['exception']
    rows.append(dict(index=index, speaker=speaker, id=manifest['id'], manifest_sha256=score['input_manifest_sha256'],
                     source=signal_stats(ref), mixture=signal_stats(mix), source_to_mixture=pair,
                     source_to_itself=measure(ref,ref), mixture_to_itself=measure(mix,mix)))
report = dict(package=summary['scorer']['pesq'], summary_sha256=digest(scores/'summary.json'), rows=rows)
(base/'evidence/inputs/arraydps-pesq-identity.json').write_text(json.dumps(report,indent=2)+'\n')
print([(r['index'], r['source_to_itself'], r['mixture_to_itself']) for r in rows],flush=True)
