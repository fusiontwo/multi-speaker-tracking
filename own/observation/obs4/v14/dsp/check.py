"""Host C execution, no labels, against every stored FP32 routing score."""
import ctypes,time,json
from v14.infer import *
base_dir=root/'dsp'
lib=ctypes.CDLL(str(base_dir/'libroute.so'))
func=lib.obs4_route
func.argtypes=[ctypes.c_void_p]*5
func.restype=ctypes.c_int
def export(model,t):
    assert bool((model.mask==1).all())
    return np.concatenate([model.mean[:64].numpy(),model.scale[:64].numpy()]+[p.detach().numpy().ravel() for p in model.parameters()]+[np.array([t],'f')])
m=np.stack([export(*p) for p in pair(13,False)]);assert m.shape==(2,5293)
elapsed=[];flips=0;error=0;torch.set_num_threads(1)
for num,r in enumerate(records('ov30')):
    d=read(root/'cache'/(r['id']+'.npz'))
    a,b=[f(Reference(),d['p'],d['common'],d['scout']) for f in (base.preview,preview)]
    v,l,x=[np.ascontiguousarray(np.stack([a[k],b[k]],1),dtype='u1' if k==1 else 'f') for k in (1,2,3)]
    assert x.shape==(len(x),2,2,3,64)
    output=np.empty((len(x),2),'f')
    with np.load(root/'results'/(r['id']+'.npz')) as z:
        expected=z['utility'];choice=z['action_route']
    for i in range(len(x)):
        pp=[t.ctypes.data for t in (m,x[i],l[i],v[i],output[i])]
        start=time.perf_counter_ns()
        ans=func(*pp)
        elapsed.append(time.perf_counter_ns()-start)
        flips+=int(ans!=choice[i])
    error=max(error,float(abs(expected-output).max()))
    if not num:
        k=np.unique(np.r_[0:4,np.flatnonzero(choice)[:4]])
        np.savez(base_dir/'vectors.npz',m=m,x=x[k],l=l[k],v=v[k],u=expected[k],action=choice[k])
result=dict(host='x86_64 CPU, includes ctypes call only',samples=len(elapsed),action_changes=flips,max_abs_utility=error,
            p50_p95_p99_us=np.percentile(elapsed,[50,95,99]).__truediv__(1000).tolist(),weight_bytes=m.nbytes,input_bytes=x[0].nbytes+l[0].nbytes+v[0].nbytes)
print(result)
(base_dir/'result.json').write_text(json.dumps(result,indent=2))
assert error<.001 and flips==0
