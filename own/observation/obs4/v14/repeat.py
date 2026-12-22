"""Clock-paced single-view replay, using packed activity (not rounded probabilities) as the decision."""
import os
from v11.live import Adaptive,bench,Nemotron,PhaseCoder,UMA,Path,torch,np,json,sys
from v9.live import check
from inference.arrays import array
from v14.infer import Step

class Agent:
    def __init__(self,v):
        self.step=Step()
    def run(self,*x):
        d=self.step.run(*x)
        s=d['candidate']=d.pop('slot')
        d['q']=(d['correct'][...,None]*(s[...,None]==np.arange(8))).reshape(1,24,8)
        return d

class Live(Adaptive):
    def __init__(self,n,p,xyz,v):
        self.nemo,self.phase,self.xyz,self.mode=n,p,xyz,v
        self.agent=Agent(v);self.reset()
    def reset(self):
        self.s=self.nemo.init(1);self.agent.step.reset()
        self.hist=self.agent.step.hist
        self.ring=np.zeros((5600,len(self.xyz)),'f');self.i=0

def size(obj):
    return sum(x.nbytes for x in vars(obj).values() if isinstance(x,np.ndarray))
if __name__=='__main__':
    device=sys.argv[1];torch.set_num_threads(int(os.getenv("CLOCK_THREADS",3)))
    if device=='cuda':
        assert torch.cuda.mem_get_info()[0]>8000*2**20
        torch.cuda.set_per_process_memory_fraction(.30)
    n=Nemotron('0.32',device);p=PhaseCoder().to(device)
    for tag in sys.argv[2:]:
        v=tag.split('_')[0]
        if tag.endswith('_q8'):
            assert device=='cpu' and tag==sys.argv[-1]
            torch.ao.quantization.quantize_dynamic(n.m.encoder,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
        tests=check(Live(n,p,array(8),v))
        e=Live(n,p,UMA,v)
        for _ in range(33):e.push(np.zeros((160,16),'f'))
        if device=='cuda':
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        label=os.getenv("CLOCK_PREFIX","repeat_")+device+'_'+tag;bench.RAW=Path('v14/results')
        report=bench.paced(e,steps=180,label=label)
        report.update(tests=tests,ring=e.ring.nbytes,history=size(e.hist),reference=sum(size(a) for a in e.agent.step.ref),params=sum(p.numel() for m,_ in e.agent.step.models for p in m.parameters()))
        if device=='cuda':report.update(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        if tag.endswith('_q8'):
            with np.load(bench.RAW/('paced_'+os.getenv("CLOCK_PREFIX","repeat_")+'cpu_'+v+'.npz')) as a,np.load(bench.RAW/('paced_'+label+'.npz')) as b:
                l=min(len(a['action']),len(b['action']))
                report.update(paired=l,base_mae=float(abs(a['base'][:l]-b['base'][:l]).mean()),action_flips=int((a['action'][:l]!=b['action'][:l]).sum()),activity_flips=int((a['activity'][:l]!=b['activity'][:l]).sum()))
        print(report,flush=True)
        (bench.RAW/('paced_'+label+'.json')).write_text(json.dumps(report,indent=2))
