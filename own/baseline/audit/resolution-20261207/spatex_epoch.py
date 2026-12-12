"""Reconstruct every fixed-4 SIR draw in epoch zero, cross-check against full native renders."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TREE=ROOT/".artifacts/src/spatex"
sys.path.insert(0,str(TREE))
from src.training.dataset import LibriSpeechTSEDataset


@lru_cache(maxsize=None)
def info(p):
    with sf.SoundFile(p) as f:
        return len(f), f.samplerate


def draw(ds, idx):
    rng,torch_rng,seed=ds._rng_for_index(idx)
    target=rng.choice(ds.speaker_ids)
    others=rng.sample([s for s in ds.speaker_ids if s!=target], ds.n_interferers)
    sources=rng.sample(ds.speaker_utts[target],2)+[rng.choice(ds.speaker_utts[s]) for s in others]
    for p,n in zip(sources,[ds.segment_samples,ds.enrollment_samples]+[ds.segment_samples]*len(others)):
        frames,rate=info(p)
        length=math.ceil(frames*ds.sr/rate)
        if length>n:
            rng.randint(0,length-n)
    az=ds._sample_azimuths(1+len(others),rng)
    ds._sample_array(rng,torch_rng)
    # Native room placement/inverse Sabine consume no Python random draws once
    # reverb time, the three dimensions and the common range have been sampled.
    rt60=rng.uniform(*ds.rt60_range)
    for dimension in ("length","width","height"):
        rng.uniform(*ds.room_dim_range[dimension])
    rng.uniform(*ds.source_distance_range)
    sir=[rng.uniform(-5,5) for _ in others]
    return seed,az,sir,rt60


def main():
    torch.set_num_threads(1)
    cfg_path=ROOT/".artifacts/outputs/spatex-fixed4-retrain-20261202/run/config.json"
    cfg=json.loads(cfg_path.read_bytes())
    result=dict(config_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),epoch=0,splits={})
    for name,seed in (("train",230),("val",42)):
        ds=LibriSpeechTSEDataset(**cfg[name+"_data"],random_seed=seed,return_source_components=True)
        records=[]
        controls=[]
        for i in range(len(ds)):
            sample,az,sir,rt=draw(ds,i)
            records.append([*az,*sir])
            if i in (0,17,len(ds)//2,len(ds)-1):
                row=ds[i]
                assert row["metadata"]["sample_seed"]==sample and row["metadata"]["source_azimuths_deg"]==az
                assert row["metadata"]["rt60"]==rt and row["metadata"]["sir_db"]==sir[-1]
                sources=row["source_components"]
                assert torch.equal(row["mixture"],sources[0]+sources[1]+sources[2]) and torch.equal(row["target"],sources[0])
                powers=sources[:,:4].double().square().mean(dim=(1,2))
                measured=(10*torch.log10(powers[:1]/powers[1:])).tolist()
                np.testing.assert_allclose(measured,sir,atol=1e-4,rtol=0)
                controls.append(dict(index=i, sample_seed=sample, az=az, sampled_sir=sir,waveform_sir=measured))
        rows=np.array(records)
        angles=np.deg2rad(rows[:,0])
        sir=rows[:,3:]
        sector=np.floor(rows[:,0]/45).astype(int)
        result["splits"][name]=dict(n=len(ds), ordered_draws_sha256=hashlib.sha256(rows.astype("<f8").tobytes()).hexdigest(),
            mean_sir_db=sir.mean(axis=0).tolist(), target_louder_pairwise=(sir>0).mean(axis=0).tolist(),
            target_loudest=float((sir>0).all(axis=1).mean()),
            correlations_sin_cos_by_interferer=np.corrcoef(np.stack([np.sin(angles),np.cos(angles),*sir.T]))[:2,2:].tolist(),
            per_45_degree_sector=[dict(n=int((sector==k).sum()),mean_sir_db=sir[sector==k].mean(axis=0).tolist()) for k in range(8)],
            control_renders=controls)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
