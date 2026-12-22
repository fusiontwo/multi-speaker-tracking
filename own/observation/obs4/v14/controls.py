"""Same posterior and PhaseCoder on OV30. Separate evaluation of the early fusion heads."""
from v14.infer import records,root,atomic,torch,np,Path
import v12.infer as original
from v14.score import references,identity,ordered,mapped,write
import time
if __name__=='__main__':
    torch.set_num_threads(1)
    original.root=root
    for r in records('ov30'):
        f=root/'results'/('fusion_'+r['id']+'.npz')
        if f.exists():continue
        while not all((root/'cache'/(r['id']+'_'+k+'.npz')).exists() for k in ('ac','pc')):time.sleep(5)
        out=original.legacy(r)
        atomic(f,**{k:np.packbits(h,axis=-1) for k,h in out.items()})
        print(f,flush=True)
    rows=[]
    for r,mask,y in references('ov30'):
        with np.load(root/'cache'/(r['id']+'_ac.npz')) as z:b=z['p'][:len(y)]>=.5
        ab=identity(y,b);old=mapped(y,b,ab)
        with np.load(root/'results'/('fusion_'+r['id']+'.npz')) as z:
            for k in z.files:
                h=ordered(np.unpackbits(z[k],axis=-1).astype(bool),mask)
                v=mapped(y,h,identity(y,h));anchor=mapped(y,h,ab)
                assert not (b&~h).any()
                recovered=(y&~old&anchor).sum();fp=(h&~b).sum()-recovered
                m=y.sum(1);n=h.sum(1)
                err=np.maximum(m,n)-(y&v).sum(1)
                rows.append(dict(id=r['id'],model=k,ref=y.sum(),err=err.sum(),miss=(m-n).clip(0).sum(),fa=(n-m).clip(0).sum(),recovered=recovered,fp=fp,net=recovered-fp))
    write(root/'results/fusion.csv',rows)
