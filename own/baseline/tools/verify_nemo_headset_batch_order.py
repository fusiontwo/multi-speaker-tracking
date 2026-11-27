"""Recover the original NeMo batch positions of paired headset sessions from the completed runs."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import torch
from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def measure(name, pairs):
    folder = root/'outputs'/name
    native = read(inputs/(name+'-native-score.json'))
    packed = folder/'predictions.pt.zst'
    seal = read(folder/'predictions.pt.sha256.json')
    assert sha(packed)==seal['compressed_sha256']
    blob = subprocess.check_output(['zstd','-dqc','--',packed])
    assert hashlib.sha256(blob).hexdigest()==seal['original_sha256']==native['predictions_sha256']
    values = torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
    del blob
    path = folder/'audio.jsonl'
    cmd = read(folder/'command.json')
    assert 'batch_size=32' in cmd and not any(x.startswith('presort_manifest=') for x in cmd)
    assert Path(values['metadata']['manifest_path'])==path
    sorted_rows = read_and_maybe_sort_manifest(str(path),try_sort=True)
    ids = [Path(row['audio_filepath']).stem for row in sorted_rows]
    assert ids == values['metadata']['recording_ids'] and len(set(ids))==160
    log = root/'logs'/(name+'.log')
    assert sha(log)==native['raw_inference_log_sha256']
    blocks = re.findall(r'\] batch (\d+): f1_acc=',log.read_text(errors='replace'))
    assert list(map(int,blocks))==list(range(5))
    positions = {uid:i for i,uid in enumerate(ids)}
    results = {}
    for meeting, sessions in pairs.items():
        i,j = [positions[s] for s in sessions]
        a,b = [values['predictions'][k] for k in (i,j)]
        assert a.shape==b.shape
        results[meeting] = dict(sessions=sessions,positions=[i,j],batches=[i//32,j//32],
                                identical_posteriors=torch.equal(a,b))
    return dict(manifest_sha256=sha(path),log_sha256=sha(log),prediction_sha256=seal['original_sha256'],
                count=len(ids),duration_tie_group_sizes=dict(Counter(Counter(r['duration'] for r in sorted_rows).values())),
                batch_size=32,batches=len(blocks),meetings=results)


def main(pilot):
    chime = read(inputs/'nemo-nsf-chime-headset-full.json')
    pairs = {k:list(v['sessions']) for k,v in chime['rows'].items()}
    runs = {}
    for latency in (['0.32'] if pilot else ['30.4','1.04','0.64','0.32']):
        pair = read(inputs/f'nemo-nsf-mhm-{latency}-repeat-frames.json')
        for name in ([pair['primary']] if pilot else [pair['primary'],pair['repeat']]):
            results = measure(name,pairs)
            runs[name] = results
            print(name,sum(v['batches'][0]==v['batches'][1] for v in results['meetings'].values()),
                  sum(v['identical_posteriors'] for v in results['meetings'].values()),flush=True)
    receipt=dict(chime_inputs_sha256=sha(inputs/'nemo-nsf-chime-headset-full.json'),runs=runs,
                 scope='Batch positions from the original saved posterior metadata and official duration ordering, checked against five batch log entries. No model rerun. Other unobserved manifests or backend batch kernels are outside this comparison.')
    out=inputs/('nemo-nsf-headset-native-batches-'+('pilot' if pilot else 'full')+'.json')
    if out.exists():
        assert read(out)==json.loads(json.dumps(receipt))
    else:
        out.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
