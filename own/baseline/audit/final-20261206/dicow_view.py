import json
import os
from pathlib import Path
import runpy
import sys
import time

here=Path(__file__).resolve().parent
base=here.parents[1]
sys.path.insert(0,str(base/'recipes'))
from dicow_batch_checkpoints import input_signature
from utils.trainers import CustomTrainer
import numpy as np
method=CustomTrainer.prediction_step

def capture(self,model,inputs,*a,**kw):
    seen={k:input_signature(v[:1]) for k,v in inputs.items() if hasattr(v,'shape') and v.ndim}
    cfg=getattr(model,'generation_config',None)
    Path('special-ids.json').write_text(json.dumps({key:getattr(cfg,key,None) for key in ('pad_token_id','eos_token_id','decoder_start_token_id')}))
    masks={k:v.detach().cpu().numpy() for k,v in inputs.items() if 'mask' in k}
    began=time.time()
    loss,tokens,labels=method(self,model,inputs,*a,**kw)
    Path('decode-timing.json').write_text(json.dumps(dict(begin=began,end=time.time())))
    np.savez_compressed('pair.npz',tokens=tokens.detach().cpu().numpy(),**masks)
    Path('pair-inputs.json').write_text(json.dumps(seen))
    return loss,tokens,labels

CustomTrainer.prediction_step=capture
runpy.run_path(str(here.parent/'completion-20261203/dicow/tail/view.py'),run_name='__main__')
