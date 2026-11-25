"""Compare frame posteriors from independent full raw NeMo evaluations before segmentation."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess

import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('primary')
parser.add_argument('repeat')
args = parser.parse_args()
torch.set_num_threads(1)


def load(name):
    folder=root/'outputs'/name
    native=json.loads((base/'evidence/inputs'/(name+'-native-score.json')).read_text())
    compressed=folder/'predictions.pt.zst'
    if compressed.is_file():
        with compressed.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==json.loads((folder/'predictions.pt.sha256.json').read_text())['compressed_sha256']
        raw=subprocess.check_output(['zstd','-qdc','--',compressed])
    else:
        raw=(folder/'predictions.pt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==native['predictions_sha256']
    payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    meta=payload['metadata']
    assert Path(meta['manifest_path'])==folder/'audio.jsonl'
    ids=meta['recording_ids']
    assert len(set(ids))==native['recordings']==len(ids)
    return dict(zip(ids,payload['predictions'],strict=True)),native


a,primary = load(args.primary)
b,repeat = load(args.repeat)
assert a.keys()==b.keys() and primary['raw_inference_log_sha256']!=repeat['raw_inference_log_sha256']
rows=[]
for uid in sorted(a):
    x,y=a.pop(uid),b.pop(uid)
    assert x.dtype==y.dtype and x.shape==y.shape and x.shape[-1]==8
    diff=(x.float()-y.float()).abs()
    assert torch.isfinite(diff).all()
    folder_a=root/'outputs'/args.primary
    folder_b=root/'outputs'/args.repeat
    rttms=[d/'rttm'/(uid+'.rttm') for d in (folder_a,folder_b)]
    assert not rttms[0].samefile(rttms[1])
    rows.append(dict(uid=uid,shape=list(x.shape),dtype=str(x.dtype),
                     primary_tensor_sha256=hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                     repeat_tensor_sha256=hashlib.sha256(y.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                     different_elements=int((diff!=0).sum()),max_abs_difference=float(diff.max()),
                     rttm_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in rttms]))
report=dict(primary=args.primary,repeat=args.repeat,recordings=len(rows),
            all_elements=sum(torch.Size(v['shape']).numel() for v in rows),
            different_elements=sum(r['different_elements'] for r in rows),maximum_absolute_difference=max(r['max_abs_difference'] for r in rows),
            identical_rttms=sum(r['rttm_sha256'][0]==r['rttm_sha256'][1] for r in rows),rows=rows)
(base/'evidence/inputs'/(args.primary+'-repeat-frames.json')).write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'},flush=True)
