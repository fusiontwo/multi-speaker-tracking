"""Verify that a bounded CUDA allocator preserves the native two-excerpt NeMo outputs."""
import hashlib
import json
from pathlib import Path

import torch


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
records = []
tensors = []
for name in ('nemo-batch-pair','nemo-batch-pair-capped'):
    folder = root/'outputs'/name
    manifest = [json.loads(line) for line in (folder/'audio.jsonl').read_text().splitlines()]
    assert len(manifest)==2 and all(r['duration']==30 for r in manifest)
    path = folder/'predictions.pt'
    result = torch.load(path,map_location='cpu',weights_only=True)
    uids = result['metadata']['recording_ids']
    assert set(uids)=={Path(r['audio_filepath']).stem for r in manifest}
    tensors.append(dict(zip(uids,result['predictions'],strict=True)))
    files = {r['audio_filepath']:Path(r['audio_filepath']).resolve() for r in manifest}
    record = dict(run=name,inputs={Path(k).stem:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()},
                  rttm={uid:hashlib.sha256((folder/'rttm'/(uid+'.rttm')).read_bytes()).hexdigest() for uid in uids},
                  predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  command=json.loads((folder/'command.json').read_text()))
    records.append(record)
first,second=records
assert first['inputs']==second['inputs'] and first['rttm']==second['rttm']
assert tensors[0].keys()==tensors[1].keys()
assert all(torch.equal(value,tensors[1][uid]) for uid,value in tensors[0].items())
flags=lambda cmd:[x for x in cmd[2:] if not x.startswith(('dataset_manifest=','out_rttm_dir=','out_preds_tensors='))]
assert flags(first['command'])==flags(second['command'])
memory=json.loads((root/'outputs/nemo-batch-pair-capped/cuda-memory.json').read_text())
report=dict(runs=records,allocator=memory,identical_elements=sum(t.numel() for t in tensors[0].values()),rttm_pairs=2)
(base/'evidence/inputs/nemo-allocator-pair.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['identical_elements'],memory['peak_reserved_bytes'],flush=True)
