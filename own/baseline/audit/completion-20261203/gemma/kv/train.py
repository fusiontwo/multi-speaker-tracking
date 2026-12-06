"""Repeat exactly the registered diagnostic plan with the validated KV training path."""
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import real_gates as r
sys.path.insert(0,str(HERE/'pilot-code'))
import pllm_gemma3n as train
import torch
def main():
    assert Path(train.__file__).resolve()==(HERE/'pilot-code/pllm_gemma3n.py').resolve()
    g2=json.loads((HERE/'g2.json').read_bytes())
    assert g2['status']=='PASS' and g2['implementation_sha256']==r.digest(HERE/'sharing.py')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out=r.OUT/'gemma-runs'/r.REV/'g3-cpu-shared-kv-five-updates/train'
    args=['--licensed','--model-dir',str(r.SNAP),'--device','cpu','--plan',str(HERE.parent/'g3-plan.json'),'--out',str(out),'--max-minutes','230']
    while True:
        train.cmd_train(args)
        ck=out/'resume.pt'
        state=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
        cursor=state['state']
        assert state['revision']==r.REV
        if cursor['done']:
            records=list(map(json.loads,(out/'train.jsonl').read_bytes()[:state['log_end']].splitlines()))
            roster=json.loads((HERE.parent/'g3-roster.json').read_bytes())['stages']
            assert cursor['global_step']==len(records)==5 and all(row['examples']==spec['examples'] for row,spec in zip(records,roster,strict=True))
            r.save('kv/g3-training.json',dict(**cursor,checkpoint=str(ck),sha256=r.digest(ck),
                                             g2_sha256=r.digest(HERE/'g2.json'),examples=40))
            return
if __name__=='__main__':
    main()
