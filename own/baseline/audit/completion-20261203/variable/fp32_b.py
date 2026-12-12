"""Independent FP32 native-evaluator forward and waveform retention for the unmatched target."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'spatex-ditd-followup'
sys.path.insert(0,str(SRC))
import score
OUT=score.ART/'outputs/spatex-ditd-fp32-b-20261203'
TARGETS=('9ch_unmatch','10ch_unmatch')

def read(p):return json.loads(p.read_bytes())
def put(p,row):
    t=p.with_suffix('.pending')
    t.write_text(json.dumps(row,allow_nan=False)+'\n')
    os.replace(t,p)

def run(subset,control):
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0,str(score.TREE))
    from pact.inference import load_model,extract,encode_azimuth
    from src.helpers.utils import compute_itd_gccphat,delta_ITD_gccphat as itd_gccphat
    from src.training.network_TACDeFTAN2 import _spatial_metric_values
    from src.training.dataset import SavedTSETestset,array_agnostic_collate_fn,unpack_batch,model_auxiliary_kwargs
    assert torch.__version__=='2.8.0+cu128' and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))<=2
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    n=score.MICS[subset]; path=score.get_subset_path(subset)
    conf=read(score.EXTRA); test=conf['test_data']
    assert conf['model_params']['cue_mode']=='doa_only' and conf['model_params']['max_n_mics']==10
    cp=score.TREE/'checkpoints/spatex_variable.pt'
    assert score.file_hash(cp)==score.CKPT_SHA
    model=load_model(str(score.EXTRA),str(cp),'cpu')
    ds=SavedTSETestset(str(path),max_n_mics=n,**{k:test[k] for k in ('azim_type','alpha','d_model')})
    assert ds.indices==[f'{i:06}' for i in range(500)]
    score.signed_control(compute_itd_gccphat,torch)
    inputs={str(Path(rel)):h for h,rel in (line.split(maxsplit=1) for line in (score.DATA/'files.sha256').read_text().splitlines())}
    folder=OUT/subset;folder.mkdir(parents=True,exist_ok=True)
    key=score.digest(json.dumps([score.file_hash(Path(__file__)),score.file_hash(score.EXTRA),score.CKPT_SHA,
        score.file_hash(score.TREE/'src/training/eval.py'),score.file_hash(score.TREE/'src/training/dataset.py'),
        score.file_hash(score.TREE/'src/training/network_TACDeFTAN2.py'),torch.__version__,subset],sort_keys=True).encode())
    pair=np.triu_indices(n,1)
    for ix in range(1 if control else 500):
        uid=ds.indices[ix]
        receipt=folder/(uid+'.json'); wave=folder/(uid+'.npy')
        paths=[path/k/(uid+ext) for k,ext in [('mixture','.wav'),('target','.wav'),('meta','.json'),('enrollment','.wav')]]
        hashes=[score.file_hash(p) for p in paths]
        assert hashes==[inputs[str(p.relative_to(score.DATA/'extracted'))] for p in paths]
        if receipt.is_file():
            r=read(receipt)
            assert r['identity']==key and r['hashes']==hashes
            w=np.load(wave,mmap_mode='r',allow_pickle=False)
            assert w.shape==(16000,n) and score.digest(w.tobytes())==r['wave_sha256']
            if not control or r.get('api_identical'):continue
        while shutil.disk_usage(OUT).free<43_200_000_000:time.sleep(20)
        batch=array_agnostic_collate_fn([ds[ix]])
        mix,gt,enrol,cue,mask,xyz,[meta]=unpack_batch(batch)
        assert meta['n_valid_mics']==n and mask.shape==(1,n) and mask.bool().all()
        for t,p in ((mix,paths[0]),(gt,paths[1])):
            a,rate=sf.read(p,dtype='float32',always_2d=True)
            assert rate==score.FS and np.array_equal(a,t[0].T.numpy())
        encoded=encode_azimuth(meta['azim_deg'],test['d_model'],test['alpha']).reshape(1,-1)
        assert torch.equal(cue,encoded)
        start=time.monotonic()
        with torch.inference_mode():
            pred,loss=model(mix,gt,enrol,cue,mic_mask=mask,mic_xyz=xyz,**model_auxiliary_kwargs(batch))
            assert torch.isfinite(loss) and torch.isfinite(pred).all() and pred.shape==mix.shape
            api=None
            if ix==0:
                other=extract(model,mix,xyz,meta['azim_deg'])
                api=torch.equal(other,pred)
                if not api:raise ValueError(f'{subset} native/API max difference {float((other-pred).abs().max())}')
            native=_spatial_metric_values(itd_gccphat,pred,gt,mask,score.FS)[0]
        ref=score.pair_lags(gt[0].numpy(),pair,compute_itd_gccphat,torch)
        est=score.pair_lags(pred[0].numpy(),pair,compute_itd_gccphat,torch)
        steps=np.abs(np.array(est['lag'])-ref['lag']).sum().item()
        assert est['lag']==est['native_lag'] and ref['lag']==ref['native_lag'] and abs(native-125*steps/len(pair[0]))<1e-4
        inter=np.ascontiguousarray(pred[0].T.numpy()); pending=wave.with_suffix('.pending')
        with pending.open('wb') as fd:np.save(fd,inter,allow_pickle=False)
        os.replace(pending,wave)
        put(receipt,dict(identity=key,subset=subset,scene=uid,hashes=hashes,ref=ref['lag'],pred=est['lag'],steps=steps,
            pairs=len(pair[0]),native_us=native,wave_sha256=score.digest(inter.tobytes()),api_identical=api,seconds=time.monotonic()-start))
    assert not torch.cuda.is_initialized()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('subset',choices=TARGETS);p.add_argument('--control',action='store_true')
    args=p.parse_args();run(args.subset,args.control)
