"""Read back every frozen tensor through the batch unpacker. Exercise the report arithmetic on controlled scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shared import *
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PRA_NUM_THREADS='2',
                  MPLCONFIGDIR=str(HERE/'cache/mpl'),XDG_CACHE_HOME=str(HERE/'cache'))
import torch
from src.training.dataset import unpack_batch,model_auxiliary_kwargs
from report import stats,historical,paired_contrast
from service import admitted,STAGES
from worker import leases


def main():
    torch.set_num_threads(2)
    meta=read(HERE/'preflight.json')
    assert meta['registration']==sha(HERE/'PREREG.md') and sha(INPUT/'hold3.pt')==sha(GATE/'gate3_state.pt')==HOLD
    n=0
    for split,g in meta['sets'].items():
        for r in g['rows']:
            s=get_pt(filepath(split,r['i']),r['sha256'])
            assert tensor_hash(s['batch']['mixture'])==r['mix']
            for t,path in enumerate(r['target_paths']):
                batch=route(s,t)
                x,y,e,c,m,xyz,md=unpack_batch(batch,torch.device('cpu'))
                assert model_auxiliary_kwargs(batch)=={} and x.shape==(1,8,16000)
                assert [tensor_hash(v) for v in (x,y,e,c,m,xyz)]==[r['mix'],path['image'],r['enrollment'],path['cue'],r['mask'],r['xyz']]
                n+=1
    def scores(s):
        return dict(si_snr=s,si_snri=s,leakage=-2)
    c={'0':scores([2,0,-3]),'1':scores([0,2,-3]),'zero':scores([1,1,-3])}
    rows=[{'cues':c}]*16
    good=stats(rows,'0','1')
    zero=stats(rows,'zero','zero')
    assert good['D']==4 and good['joint']==16 and zero['D']==zero['joint']==0
    assert paired_contrast(zero,good)['supportive']
    assert not admitted(dict(free_mib=15000,compute_pids=[123])) and admitted(dict(free_mib=15000,compute_pids=[]))
    hist=historical()
    assert (hist['steps'],hist['normal'],hist['switched'])==(2840,16,2)
    assert len(STAGES)==10 and n==96 and not torch.cuda.is_initialized()
    dump(HERE/'cpu-readiness.json',dict(passed=True,historical=hist,restored_source_paths=n,train_updates_per_arm=12,
         total_presentations_per_arm=24,native_forward_calls=0,cuda_initialized=torch.cuda.is_initialized(),endpoint_evaluations_per_state=192))
    print('Verified frozen source tensors, all routed inputs, 10-stage plan and endpoint arithmetic.')


if __name__=='__main__':
    main()
