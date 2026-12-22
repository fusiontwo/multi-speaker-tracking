"""Training-only reader for frozen recording splits. No held-out labels."""
from v12.model import make,root,np,torch
from v9.cache import pack
from data.scenes import RAW,manifest,atomic
from training.features import annotation,match
import json,sys,time
def labels(r):
    if r['annot'].endswith('rttm'):return annotation(r)[0]
    y=np.zeros_like(annotation(r)[0])
    for ref in json.load(open(r['annot'])):
        for _,s,e in ref['word_timing'] or [('',ref['start_time'],ref['end_time'])]:
            y[max(0,int(np.ceil(s*100-.5))):int(np.ceil(e*100-.5)),r['spk'].index(ref['speaker_id'])]=True
    return y
def read(p):
    with np.load(p) as f:return {k:f[k].astype('f') for k in ['p','common','scout','space']}
def examples(d,y):
    p=d['p'];n=len(p)
    assert 0<=24*n-len(y)<24
    mapping=match(y,p.reshape(-1,8)[:len(y)]>=.5)[0]
    target=np.pad(mapping,((0,n*24-len(y)),(0,0))).reshape(n,3,8,8)
    f=make(d)
    hit=np.take_along_axis(target,f['slot'][:,:,None,None],axis=-1)[...,0]
    excess=target.sum(-1)<=1
    f['valid'] &= np.arange(n*24).reshape(n,3,8)<len(y)
    exact=(target==(p.reshape(n,3,8,8)>=.5)).all(-1)
    return dict(x=f['x'].astype('f2'),logit=f['logit'],valid=f['valid'],y=np.stack([hit,excess,exact],-1))
def gen(split):
    if split in ('train','dev'):
        for r in json.load(open(root/'forced'/(split+'.json'))):
            yield examples(read('v9/cache/'+split+'_'+r['id']+'.npz'),labels(r))
    elif split=='aishell':
        for r in manifest('real','test'):
            d=examples(read('v9/cache/aishell_'+r['id']+'.npz'),annotation(r)[0])
            # Uniform validation subsampling *after* causal state extraction.
            yield {k:v[::5] for k,v in d.items()}
    else:
        split=split.split('_')[1]
        for i in range(32 if split=='train' else 8):
            name=f'{split}_{i:04}'
            d=read('v9/cache/syn_'+name+'.npz')
            with np.load(RAW/('audio_'+name+'.npz')) as f:y=f['y']
            for j in range(16):
                yield examples({k:v[j*24:j*24+24] for k,v in d.items()},y[j])
if __name__=='__main__':
    start=time.time()
    for part in ['dev','syn_dev','syn_train','train','aishell']:
        f=root/'cache'/('fit_'+part+'.npz')
        if f.exists():continue
        d=pack(list(gen(part)))
        assert np.isfinite(d['x']).all()
        atomic(f,**d)
        print(part,len(d['y']),d['valid'].sum(),d['y'][d['valid']].mean(0),time.time()-start,flush=True)
