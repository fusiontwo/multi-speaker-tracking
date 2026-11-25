"""Compare direct and memory-bounded official streaming frontends on unequal raw meeting excerpts."""
import argparse
import json
from pathlib import Path
import soundfile as sf
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--device',default='cuda')
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
device=torch.device(args.device)
net=SortformerEncLabelModel.restore_from(str(root/'models/nemotron/Nemotron-3-Diarization.nemo'),map_location='cpu').eval()
net=net.to(device=device,dtype=torch.bfloat16)
assert net.streaming_mode
rows=json.loads((root/'data/ami/manifest.json').read_text())
rows=[r for r in rows if r['channel']=='ihm'][:2]
length=[11*16000+53,30*16000]
data=torch.zeros((2,max(length)),device=device)
for i,(row,n) in enumerate(zip(rows,length)):
    audio,sr=sf.read(root/'data/ami'/row['file'],start=95*16000,frames=n,dtype='float32')
    assert sr==16000
    data[i,:n]=torch.from_numpy(audio).to(device)
lens=torch.tensor(length,device=device)
with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16):
    outputs=[]
    for budget in [36000,30]:
        net.max_batch_dur=budget
        x,l=net.process_signal(data.clone(),lens)
        outputs.append((x.detach().cpu(),l.cpu()))
a,l=outputs[0];b,l2=outputs[1]
assert a.shape==b.shape and torch.equal(l,l2)
reports=[]
for i,frames in enumerate(l):
    dif=(a[i].float()-b[i].float()).abs()
    used=dif[:,:frames]
    where=(used.amax(0)>0).nonzero().flatten()
    reports.append(dict(session=rows[i]['session'],samples=length[i],frames=int(frames),
                        max_abs=float(used.max()),different_elements=int((used>0).sum()),
                        different_frames=where.tolist(),padded_max_abs=float(dif.max())))
args.output.write_text(json.dumps(dict(device=str(device),direct=36000,tiled=30,records=reports),indent=2)+'\n')
print(reports)
