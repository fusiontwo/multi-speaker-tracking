"""Render and freeze all scenes without model inference."""
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shared import *
os.environ.update(CUDA_VISIBLE_DEVICES='',PRA_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1',TORIO_USE_FFMPEG_VERSION='5',MPLCONFIGDIR=str(HERE/'cache/mpl'),
                  XDG_CACHE_HOME=str(HERE/'cache'))
import torch
from src.training import network_TACDeFTAN2 as net
from src.training.dataset import LibriSpeechTSEDataset, unpack_batch,model_auxiliary_kwargs
from gates import collate
import pyroomacoustics as pra


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert pra.constants.get('num_threads')==2
    assert sha(CFG)=='c9df7ee98d51fe5beb91f2719f3e6f1e9f050323b98a50d8979314f93b27d5d2'
    rev=subprocess.check_output(['git','-C',TREE,'rev-parse','HEAD'],text=True).strip()
    assert rev=='9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'
    subprocess.run(['git','-C',TREE,'diff','--quiet','HEAD','--','src'],check=True)
    INPUT.mkdir(exist_ok=True)
    cfg=read(CFG)
    baseline=GATE/'gate3_state.pt'
    release=TREE/'checkpoints/spatex_variable.pt'
    frozen=INPUT/'hold3.pt'
    data=baseline.read_bytes()
    assert hashlib.sha256(data).hexdigest()==HOLD
    put(frozen,data)
    del data
    state=get_pt(frozen,HOLD)
    assert state['passes']==355
    initial=[]
    for arm in ('standard','paired'):
        model=net.Net(**cfg['model_params'])
        model.load_state_dict(state['model_state_dict'],strict=True)
        opt=net.optimizer(model,**cfg['optim'])
        opt.load_state_dict(state['optim_state_dict'])
        start=dict(model=state_hash(model.state_dict()),adam=state_hash(opt.state_dict()),scaler=state_hash(state['scaler_state_dict']))
        assert {int(s['step']) for s in opt.state.values()}=={2840}
        initial.append(start)
    assert initial[0]==initial[1]
    model.load_state_dict(get_pt(release,RELEASE)['model_state_dict'],strict=True)
    old=read(ROOT/'audit/spatex-paired-12step-cpu/scenes.json')['scenes']
    history=read(ROOT/'evidence/inputs/spatex-fixed4-direction-controls.json')['sets']['matched']['scenes']
    sets={}
    pools={}
    for split,key,seed,orig in [('gate','train_data',230,'known'),('validation','val_data',42,'heldout')]:
        ds=LibriSpeechTSEDataset(**cfg[key],random_seed=seed,return_source_components=True)
        pools[split]=set(ds.speaker_ids)
        ds.set_epoch(0)
        rows=[]
        for i in range(16):
            item=ds[i]
            b=collate([item])
            assert not model_auxiliary_kwargs(b)
            x=b['mixture'][0]
            im=item['source_components']
            angles=item['metadata']['source_azimuths_deg']
            cues=torch.stack([ds._get_azim_vector(a) for a in angles])
            assert x.shape==(8,16000) and im.shape==(3,8,16000) and len(angles)==3
            assert b['mic_mask'][0].bool().tolist()==[True]*4+[False]*4
            assert tensor_hash((im[0]+im[1])+im[2])==tensor_hash(x)
            assert torch.equal(b['target'][0],im[0]) and torch.equal(b['azim_vec'][0],cues[0])
            s=dict(batch=b,images=im,cues=cues)
            paths=[]
            for t in range(3):
                view=route(s,t)
                m,y,e,a,mask,geo,_=unpack_batch(view,torch.device('cpu'))
                assert torch.equal(y[0],im[t]) and torch.equal(a[0],cues[t]) and not model_auxiliary_kwargs(view)
                paths.append(dict(image=tensor_hash(y),cue=tensor_hash(a)))
            assert len({p['cue'] for p in paths})==3
            power=im[:,0].double().square().mean(-1).tolist()
            assert min(power)>1e-10
            rng,_,sample_seed=ds._rng_for_index(i)
            target=rng.choice(ds.speaker_ids)
            speakers=[target,*rng.sample([v for v in ds.speaker_ids if v!=target],2)]
            utt,enrollment=rng.sample(ds.speaker_utts[target],2)
            srcs=[str(utt),*[str(rng.choice(ds.speaker_utts[u])) for u in speakers[1:]]]
            mhash=tensor_hash(x)
            if i<4:
                saved=old[orig][i]
                assert saved['mixture_sha256']==mhash and saved['sample_seed']==sample_seed
                lo=saved['crop_start']
                assert tensor_hash(x[...,lo:lo+2048])==saved['crop_sha256']
            if split=='gate':
                assert history[i]['mixture_sha256']==tensor_hash(x[:4]) and history[i]['azimuths_deg']==angles
            f=filepath(split,i)
            save_pt(f,s)
            rows.append(dict(i=i,seed=sample_seed,speakers=speakers,source_utterances=srcs,enrollment_utterance=str(enrollment),
                             mix=mhash,enrollment=tensor_hash(e),mask=tensor_hash(mask),xyz=tensor_hash(geo),
                             azimuths=angles,power_mic0=power,target_paths=paths,sha256=sha(f)))
        offset=next(k for k in range(1,16) if all(not ({p['cue'] for p in r['target_paths']} &
                    {p['cue'] for p in rows[(i+k)%16]['target_paths'][:2]}) for i,r in enumerate(rows)))
        sets[split]=dict(rows=rows,shuffle_offset=offset,subsets=cfg[key]['subsets'])
    assert not pools['gate'] & pools['validation']
    assert len({r['mix'] for v in sets.values() for r in v['rows']})==32
    assert {r['seed'] for r in sets['gate']['rows']}.isdisjoint(r['seed'] for r in sets['validation']['rows'])
    assert sha(baseline)==HOLD and not torch.cuda.is_initialized()
    schedule={arm:[dict(step=j+1,scene=j%4,seed=8000+j,targets=targets(arm,j)) for j in range(STEPS)]
              for arm in ('standard','paired')}
    dump(HERE/'preflight.json',dict(revision=rev,config_sha=sha(CFG),hold3_sha=HOLD,release_sha=RELEASE,
         torch=str(torch.__version__),pra=pra.__version__,renderer_threads=2,amp_initial=state['scaler_state_dict'],
         common_initial=initial[0],set_counts={k:len(v) for k,v in pools.items()},speaker_pool_overlap=0,
         schedule=schedule,sets=sets,validated_target_paths=96,original_crop_matches=8,
         full_gate_active_mixture_matches=16,model_forward_calls=0,registration=sha(HERE/'PREREG.md')))
    print('CPU preflight passed: 32 full mixtures, 96 source routes, both hold3 states identical.',flush=True)


if __name__=='__main__':
    main()
