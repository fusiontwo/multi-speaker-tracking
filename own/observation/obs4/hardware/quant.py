"""CPU-only comparison; an on-device measurement requires the actual target."""
from hardware.paced import *
torch.set_num_threads(2)
n=Nemotron()
assert not torch.cuda.is_available()
from torch.ao.quantization import quantize_dynamic
quantize_dynamic(n.m.encoder,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
print('quantized',sum('quantized' in type(m).__module__ for m in n.m.encoder.modules()),flush=True)
engine=Streaming(n,PhaseCoder(),UMA,'m5')
for _ in range(33):engine.push(np.zeros((160,16),'f'))
report=paced(engine,200,'q8')
with np.load(RAW/'paced_q8.npz') as a,np.load(RAW/'paced_m5.npz') as b:
 t=min(len(a['p']),len(b['p']))
 report.update(f32_comparable_blocks=t,mae=float(abs(a['base'][:t]-b['base'][:t]).mean()),disagree=float((a['activity'][:t]!=b['activity'][:t]).mean()),flip_action=float((a['action'][:t]!=b['action'][:t]).mean()))
print(report,flush=True)
(RAW/'paced_q8.json').write_text(json.dumps(report,indent=2))
