"""Independent waveform/QR checks and array rank diagnostics on the spread layout."""
import numpy as np
import pandas as pd
import experiment as e
import evaluate as ev

rng=np.random.default_rng(8742)
w=e.waves()
e.init()
rows=[]
for k in [2,3,4,6,8,12,16]:
    cs=np.load(e.OUT/f'catalog-{k}.npz')['channels']
    for c in (cs[rng.integers(len(cs))],np.array(e.spread(k))):
        sw=[w[i] for i in c]
        u=np.stack([e.m.template(sw,s['start']['frame']) for s in e.SLOTS],axis=-1)
        q=np.stack([np.linalg.qr(u[:,:,[i,j]])[0] for i,j in e.P],axis=2)
        coeff,coords,sim,cond=e.weights(e.CAL,c)
        for win in rng.choice(len(e.D),4,replace=False):
            x=e.m.spectrum(sw,e.D.end_frame[win]-e.m.BACK,e.m.CONTEXT)
            basis=q.reshape(len(q),k,72)
            X=x.transpose(1,0,2)
            single=(abs(X@u.conj())**2).mean(axis=1).sum(axis=0)
            joint=(abs(X@basis.conj())**2).reshape(len(q),len(x),36,2).mean(axis=1).sum(axis=(0,2))
            total=(abs(x)**2).mean(axis=0).sum()
            scores=(coeff@e.F[coords,:,win].reshape(-1))/total
            err=np.max(abs(scores-np.r_[single,joint]/total))
            assert err<1e-9,err
            rows.append(dict(k=k,channels=ev.channel_text(c),win=win,score_error=err))
ev.save_csv(rows,'qr_validation.csv')
rows=[]
for k in [2,3,4,6,8,12,16]:
    c=e.spread(k); wsub=[w[i] for i in c]
    ranks=[]; conds=[]
    for i in ev.W[::23]:
        x=e.m.spectrum(wsub,e.D.end_frame[i]-e.m.BACK,e.m.CONTEXT).transpose(1,0,2)
        sv=np.linalg.svd(x,compute_uv=False)
        ranks.extend((sv>sv[:,:1]*1e-10).sum(axis=1))
        conds.extend(sv[:,0]/sv[:,-1])
    rows.append(dict(k=k,subset=ev.channel_text(c),sample_windows=len(ev.W[::23]),
                     min_stft_rank=min(ranks),median_stft_rank=np.median(ranks),p95_stft_condition=np.quantile(conds,.95)))
ev.save_csv(rows,'stft_rank.csv')
print('waveform/QR comparisons',len(pd.read_csv(ev.RT/'qr_validation.csv'))*45,'max absolute score error',pd.read_csv(ev.RT/'qr_validation.csv').score_error.max())
