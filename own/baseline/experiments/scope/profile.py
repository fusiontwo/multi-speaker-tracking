"""Count supported dispatched operators, separately from production timings."""
import argparse
import torch
from torch.utils.flop_counter import FlopCounterMode
from .common import *

def run(part):
    torch.set_num_threads(2);torch.manual_seed(2026)
    s=read(ROOT/'protocol.json')['roster'][0]
    x=waves(s);history=read(ROOT/'frontend'/f"{s['session']}.json")
    records={}
    if part=='spatialnet':
        from baselines.spatialnet.infer_milestone import extract
        from baselines.spatialnet.system import load_trained
        model=load_trained('results/metrics/spatialnet_full_source_recovery/epoch_001.pt','cuda')[0].eval()
        with torch.inference_mode(),FlopCounterMode(display=False) as counter:extract(model,x[:SR*BLOCK],SR,'cuda')
        records['block']=int(counter.get_total_flops())
    else:
        os.environ['PYANNOTE_METRICS_ENABLED']='0'
        from pyannote.audio import Pipeline
        pipe=Pipeline.from_pretrained(str(MODEL/'community1')).to(torch.device('cuda'))
        for i in range(COUNT):
            vals={}
            for arm in ARMS if i>=WARM else ('raw',):
                y=x[:(i+1)*BLOCK*SR,0].copy()
                if arm!='raw':y[i*BLOCK*SR:]=sf.read(SCRATCH/key(s,i)/(arm+'.wav'),dtype='float32')[0]
                with torch.inference_mode(),FlopCounterMode(display=False) as counter:
                    pipe(dict(waveform=torch.from_numpy(y[None]),sample_rate=SR))
                vals[arm]=int(counter.get_total_flops())
            with torch.inference_mode(),FlopCounterMode(display=False) as counter:
                for t in history[i]['raw']['turns']:
                    y=x[round(t['start']*SR):round(t['end']*SR),0]
                    if len(y)>=.25*SR:pipe._embedding(torch.from_numpy(np.pad(y,(0,max(0,SR-len(y))))[None,None]))
            vals['embedding']=int(counter.get_total_flops());records[str(i)]=vals
    save(ROOT/f'flops_{part}.json',dict(session=s['session'],sample='dev-fit, measured supported operators; representative for other meetings, excludes CT2 Whisper and opaque kernels',counts=records))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('part');run(p.parse_args().part)
