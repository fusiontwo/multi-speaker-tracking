"""Compare the complete archived MSDWild input with the independently published calibration run."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from pyannote.audio.models.segmentation import PyanNet
from pyannote.core import Segment
from pyannote.database.util import load_rttm, load_uem

here = Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0,str(root/'audit/reaudit-community'))
from safe_ckpt import load
base = root/'.artifacts/outputs/community-published-msdwild-20261203'
protocol = root/'.artifacts/outputs/community-benchmark-msdwild/protocol'
index = json.loads((base/'frames/index.json').read_bytes())
evaluated = set((protocol/'test.lst').read_text().splitlines())
assert len(evaluated) == 490
uem = load_uem(str(protocol/'test.uem'))
torch.set_num_threads(1)
ck = load(next((base/'sources').glob('*.ckpt')))
hp = ck['hyper_parameters']
model = PyanNet(**{k:hp[k] for k in ('sincnet','lstm','linear','sample_rate','num_channels')})
model.specifications = ck['pyannote.audio']['specifications']
model.build()
model.load_state_dict(ck['state_dict'],strict=True)
model.activation = torch.nn.Softmax(dim=-1)
model.eval()
detail = {}
for uri in sorted(evaluated.intersection(index)):
    with np.load(base/'frames'/(uri+'.npz')) as data:
        n = len(data['uem'])//293
        extent = uem[uri]
        truth = load_rttm(str(protocol/'truth'/(uri+'.rttm')))[uri].crop(extent)
        labs = sorted(truth.labels())
        timeline = extent.support().to_annotation()
        timeline = timeline.rename_labels(mapping={l:'uem' for l in timeline.labels()})
        kept = np.stack([data[f'ref_{i}'].reshape(n,293) for i in range(len(labs))],axis=-1)
        extras = [k for k in data.files if k.startswith('ref_') and int(k[4:])>=len(labs) and (data[k]>=0).any()]
        valid = data['uem'].reshape(n,293).astype(bool)
        n_ref = n_valid = n_uem = 0
        for i in range(n):
            segment = Segment(i*1.25,i*1.25+5.)
            actual = truth.discretize(support=segment,resolution=5./293,duration=5.,labels=labs).data > .5
            mask = timeline.discretize(support=segment,resolution=5./293,duration=5.,labels=['uem']).data[:,0] > .5
            diff = actual != kept[i]
            n_ref += int(diff.sum())
            n_valid += int(diff[valid[i]].sum())
            n_uem += int((mask != valid[i]).sum())
        row = dict(chunks=n,labels=labs,extra_published_labels=extras,all_target_values=n*293*len(labs),all_uem_frames=n*293,
                   ref_differences=n_ref,published_uem_ref_differences=n_valid,uem_differences=n_uem)
        with sf.SoundFile(protocol/'audio'/(uri+'.wav')) as stream:
            assert stream.samplerate==16000
            middle = min(n//2, (len(stream)-80000)//20000)
            if middle >= 0:
                stream.seek(20000*middle)
                samples = stream.read(80000,dtype='float32',always_2d=True).mean(axis=1)
                waveform = torch.tensor(np.stack([samples,samples[::-1]])[:,None,:])
                with torch.inference_mode():
                    both = model(waveform).numpy()
                target = np.stack([data[f'out_{k}'][middle*293:(middle+1)*293] for k in range(7)],axis=-1)
                absdiff = np.abs(both-target)
                row.update(posterior_chunk=middle,audio_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
                           mean_abs=float(absdiff[0].mean()),max_abs=float(absdiff[0].max()),
                           reversed_mean_abs=float(absdiff[1].mean()),
                           matched_argmax_frames=int((both[0].argmax(1)==target.argmax(1)).sum()))
        detail[uri]=row
path = here/'msdwild-2024.json'
tmp = path.with_suffix('.pending')
tmp.write_text(json.dumps(dict(local_only=sorted(evaluated-set(index)),published_only=sorted(set(index)-evaluated),
    files=len(detail),ref_exact=sum(r['ref_differences']==0 for r in detail.values()),
    uem_exact=sum(r['uem_differences']==0 for r in detail.values()),
    posterior_eligible=sum('mean_abs' in r for r in detail.values()),
    posterior_within=sum(r.get('mean_abs',1)<1e-4 for r in detail.values()),
    reversed_within=sum(r.get('reversed_mean_abs',1)<1e-4 for r in detail.values()),recordings=detail),indent=1)+'\n')
tmp.replace(path)
