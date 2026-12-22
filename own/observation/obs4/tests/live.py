"""CPU. Change every sample strictly after a commitment boundary, truncate it, repeat after reset."""
import numpy as np,torch,json
from models.nemo import Nemotron
from models.phase import PhaseCoder
from inference.stream import Streaming
from data.scenes import RAW
torch.set_num_threads(1)
n=Nemotron();ph=PhaseCoder()
with np.load(RAW/'audio_dev_0000.npz') as d:
 pcm=d['x'][0].reshape(-1,160,8);xyz=d['xyz'][0]
results={}
for mode in ['m5','m6','efficient','full']:
 s=Streaming(n,ph,xyz,mode)
 def infer(samples):
  s.reset();out=[]
  for i,x in enumerate(samples):
   r=s.push(x)
   if r is not None:
    assert r['input_through']==i+1==r['frame'][0]+33
    assert r['cache']<=264 and r['fifo']<=264
    assert not ((r['base']>=.5)&~r['activity']).any()
    out.append(r)
  return out
 cutoff=24*6+9
 a=infer(pcm[:cutoff+24])
 other=pcm[:cutoff+24].copy();other[cutoff:]*=-5
 b=infer(other);c=infer(pcm[:cutoff])
 assert len(c)==6 and len(a)==len(b)==7
 for i in range(len(c)):
  for k in c[i]:
   if k=='stages_ms':continue
   np.testing.assert_array_equal(a[i][k],b[i][k]);np.testing.assert_array_equal(a[i][k],c[i][k])
 assert np.any(a[-1]['base']!=b[-1]['base'])
 results[mode]=dict(frames_checked=cutoff-9,reset=True,altered_suffix=True,cut_suffix=True,actions=[int(z['action']) for z in c],state_bytes=s.ring.nbytes)
print(results)
(RAW/'causal_test.json').write_text(json.dumps(results,indent=2))
