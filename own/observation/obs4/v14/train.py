from v14.model import *
import v12.dataset as src
import v12.fit as train
from training.features import match
import sys

def examples(d,y):
    p=d['p'];n=len(p)
    assert 0<=24*n-len(y)<24
    target=match(y,p.reshape(-1,8)[:len(y)]>=.5)[0]
    target=np.pad(target,((0,n*24-len(y)),(0,0))).reshape(n,3,8,8)
    f=make(d);b=p.reshape(n,3,8,8)>=.5
    hit=np.take_along_axis(target,f['slot'][:,:,None,None],axis=-1)[...,0]
    excess=target.sum(-1)<=b.sum(-1)
    f['valid'] &= np.arange(n*24).reshape(n,3,8)<len(y)
    exact=(target==b).all(-1)
    return dict(x=f['x'].astype('f2'),logit=f['logit'],valid=f['valid'],y=np.stack([hit,excess,exact],-1))
if __name__=='__main__':
    torch.set_num_threads(3)
    src.examples=examples
    for part in ['dev','syn_dev','syn_train','train','aishell']:
        path=root/'cache'/('fit_'+part+'.npz')
        if path.exists():continue
        d=src.pack(list(src.gen(part)))
        assert np.isfinite(d['x']).all()
        src.atomic(path,**d)
        print(part,d['valid'].sum(),d['y'][d['valid']].mean(0),flush=True)
    train.root=root
    data=train.trainset();dev=[train.prepared(k) for k in ['dev','syn_dev','aishell']]
    print([list(v.shape) for v in data])
    for name in ('full13','full42','full73','acoustic13'):train.fit(name,data,dev)
