"""Matched CPU comparison. No labels or test-threshold retuning."""
from v11.live import *
from torch.ao.quantization import quantize_dynamic
torch.set_num_threads(2)
n=Nemotron();p=PhaseCoder()
bench.RAW=Path('v11/results')
for mode in ('fp32','q8'):
 if mode=='q8':quantize_dynamic(n.m.encoder,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
 e=Adaptive(n,p,UMA)
 for _ in range(33):e.push(np.zeros((160,16),'f'))
 label='cpu_'+mode
 report=bench.paced(e,steps=120,label=label)
 with np.load(bench.RAW/('paced_'+label+'.npz')) as z:
  if mode=='fp32':base={k:z[k] for k in ['activity','action','base']}
  else:
   l=min(len(base['base']),len(z['base']))
   report.update(n=l,mae=float(abs(base['base'][:l]-z['base'][:l]).mean()),action_flips=int((base['action'][:l]!=z['action'][:l]).sum()),activity_flips=int((base['activity'][:l]!=z['activity'][:l]).sum()))
 (bench.RAW/('paced_'+label+'.json')).write_text(json.dumps(report,indent=2))
 print(report,flush=True)
