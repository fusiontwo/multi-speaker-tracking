"""Score the authors' deterministic IVA initialization and completed diffusion draws on the same first inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/arraydps-equations'
sys.path.insert(0,str(source))
from src.sampler_spatial_v1_reverb_iva_8kHz import Sampler
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_score import audio, compare, digest

parser=argparse.ArgumentParser()
parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
parser.add_argument('--cuda-memory-fraction',type=float)
args=parser.parse_args()
if args.cuda_memory_fraction is not None:
    assert args.device=='cuda' and 0 < args.cuda_memory_fraction <= 1
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
torch.set_num_threads(1)
config=OmegaConf.load(source/'conf/conf_libritts_unet1d_attention_8k.yaml')
first=json.loads((base/'evidence/inputs/arraydps-first-observations.json').read_text())
output={}
for table, experiments in first.items():
    n=experiments['speakers']
    channels=experiments['channels']
    folder=root/f'data/arraydps/merl-{n}mix-test/0000'
    specs=experiments['waveforms']
    spec=specs['mix']
    assert digest(folder/spec['file'])==spec['sha256']
    signal,rate=sf.read(folder/spec['file'],dtype='float32',always_2d=True)
    assert rate==8000 and len(signal)==spec['frames']
    reference=np.stack([audio(folder,specs[f's{i+1}']) for i in range(n)])
    waveform=torch.from_numpy(signal[:,np.array(channels)-1].T.copy()).unsqueeze(0).to(args.device)
    pad=(1<<(len(signal)-1).bit_length())-len(signal)
    sampler=Sampler(None,None,config,n_spks=n,n_ch=len(channels))
    with torch.no_grad():
        padded=torch.nn.functional.pad(waveform,(0,pad))
        samples=sampler.IVA(padded)[0,:,:len(signal)].cpu().numpy()
    estimates=compare(reference,samples.astype('float64'))
    scores=json.loads((root/f'outputs/arraydps-table{table}-scores/0000.json').read_text())
    ml=experiments['maximum_likelihood_trial']
    selected=scores['trials'][ml]
    assert selected['metrics']==experiments['trials'][ml]['reference_channel_metrics']
    output[table]=dict(id=experiments['id'],device=args.device,speakers=n,channels=channels,padding=pad,mixture_sha256=spec['sha256'],
                       iva_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),iva=estimates,
                       diffusion_ml_trial=ml,diffusion_metrics=selected['metrics'],diffusion_per_source=selected['per_source'])
    print(table,estimates['metrics']['SI_SDR_dB'],selected['metrics']['SI_SDR_dB'],flush=True)
report=dict(torch=torch.__version__,iva_source_sha256=digest(source/'src/IVA.py'),records=output)
(base/'evidence/inputs'/('arraydps-iva-first-'+args.device+'.json')).write_text(json.dumps(report,indent=2)+'\n')
