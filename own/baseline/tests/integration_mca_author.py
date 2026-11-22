"""GPU integration: author's cACGMM against independent CPU implementation."""
import json
from pathlib import Path
import numpy as np
import cupy as cp
from baselines.mca_dcf_ds.official_spatial import source_modules
from baselines.mca_dcf_ds.spatial_clustering import trainer_class


def main():
    stft,GSS,_,_,provenance=source_modules()
    import importlib
    istft=importlib.import_module('gss_mask.core.stft_module').istft
    rng=np.random.default_rng(2026)
    audio=rng.standard_normal((4,5000))*.05
    restored=istft(stft(cp.asarray(audio)))[:,:audio.shape[-1]]
    waveform_error=float(np.max(np.abs(restored-audio)))
    assert waveform_error<1e-10
    obs=rng.standard_normal((4,61,9))+1j*rng.standard_normal((4,61,9))
    activity=np.ones((3,61),bool);activity[0,35:]=False;activity[1,:25]=False
    gpu=cp.asnumpy(GSS(iterations=20,iterations_post=1)(cp.asarray(obs),activity))
    initial=np.where(activity,1.,1e-10);initial/=initial.sum(0,keepdims=True)
    initial=np.broadcast_to(initial,(9,3,61)).copy();mask=np.broadcast_to(activity,(9,3,61)).copy()
    trainer=trainer_class()()
    cpu=trainer.fit(obs.transpose(2,1,0),initialization=initial,iterations=20,
        source_activity_mask=mask,weight_constant_axis=(-1,),covariance_norm='eigenvalue',
        eigenvalue_floor=1e-10,affiliation_eps=1e-10).predict(obs.transpose(2,1,0)).transpose(1,2,0)
    posterior_error=float(np.max(np.abs(gpu-cpu)))
    assert posterior_error<1e-7
    result=dict(status='passed',scope='synthetic numerical parity and channel-preserving STFT reconstruction only',
                stft_max_absolute_error=waveform_error,posterior_max_absolute_error=posterior_error,
                shape=list(gpu.shape),seed=2026,**provenance)
    Path('results/logs/mca_author_numeric_parity.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()
