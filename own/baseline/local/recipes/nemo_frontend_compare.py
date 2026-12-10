"""Compare direct and memory-bounded official streaming frontends on unequal raw meeting excerpts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import soundfile as sf
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--device',default='cuda')
parser.add_argument('--full-sdm',action='store_true',help='compare both full AMI SDM meetings ES2004a and ES2004b at the evaluation memory budgets')
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
device=torch.device(args.device)
if fraction:=os.environ.get('NEMO_FRONTEND_CUDA_MEMORY_FRACTION'):
    assert device.type=='cuda' and 0<float(fraction)<=1
    torch.cuda.set_per_process_memory_fraction(float(fraction))
net=SortformerEncLabelModel.restore_from(str(root/'models/nemotron/Nemotron-3-Diarization.nemo'),map_location='cpu').eval()
net=net.to(device=device,dtype=torch.bfloat16)
assert net.streaming_mode
rows=json.loads((root/'data/ami/manifest.json').read_text())
if args.full_sdm:
    rows=sorted((r for r in rows if r['channel']=='sdm' and r['session'] in ('ES2004a','ES2004b')),key=lambda r:r['session'])
    assert len(rows)==2
    length=[r['frames'] for r in rows]
    budget_seconds=3000
    start=0
else:
    rows=[r for r in rows if r['channel']=='ihm'][:2]
    length=[11*16000+53,30*16000]
    budget_seconds=30
    start=95*16000
data=torch.zeros((2,max(length)),device=device)
hashes=[]
for i,(row,n) in enumerate(zip(rows,length)):
    wav=root/'data/ami'/row['file']
    audio,sr=sf.read(wav,start=start,frames=n,dtype='float32')
    assert sr==16000 and len(audio)==n
    with wav.open('rb') as f:hashes.append(hashlib.file_digest(f,'sha256').hexdigest())
    data[i,:n]=torch.from_numpy(audio).to(device)
del audio
if args.full_sdm:
    provenance=Path(__file__).resolve().parents[1]/'evidence/inputs/ami-sdm-provider.json'
    expected={Path(row['member']).name:row['sha256'] for row in json.loads(provenance.read_text())['files']}
    assert hashes==[expected[Path(row['file']).name] for row in rows]
lens=torch.tensor(length,device=device)
with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16):
    outputs=[]
    for budget in [36000,budget_seconds]:
        net.max_batch_dur=budget
        x,l=net.process_signal(data,lens)
        outputs.append((x.detach().cpu(),l.cpu()))
a,l=outputs[0];b,l2=outputs[1]
assert a.shape==b.shape and torch.equal(l,l2)
reports=[]
for i,frames in enumerate(l):
    frames=int(frames)
    count=0
    first=[]
    different_frames=0
    max_abs=padded_max=0.
    limit=32 if args.full_sdm else frames
    for t in range(0,a.shape[2],2048):
        dif=(a[i,:,t:t+2048].float()-b[i,:,t:t+2048].float()).abs()
        padded_max=max(padded_max,float(dif.max()))
        if t>=frames:continue
        used=dif[:,:frames-t]
        change=(used.amax(0)>0).nonzero().flatten()
        count+=int((used>0).sum())
        different_frames+=len(change)
        first.extend((change[:max(0,limit-len(first))]+t).tolist())
        max_abs=max(max_abs,float(used.max()))
    reports.append(dict(session=rows[i]['session'],samples=length[i],frames=frames,source_sha256=hashes[i],
                        max_abs=max_abs,different_elements=count,different_frame_count=different_frames,
                        first_different_frames=first,padded_max_abs=padded_max,
                        feature_hashes=[hashlib.sha256(x[i].contiguous().view(torch.uint8).numpy()).hexdigest() for x in (a,b)]))
    if not args.full_sdm:
        reports[-1]['different_frames']=first
args.output.write_text(json.dumps(dict(device=str(device),torch=str(torch.__version__),direct=36000,tiled=budget_seconds,
                                      dtype=str(a.dtype),records=reports),indent=2)+'\n')
print(reports,flush=True)
