"""Verify all registered G3 test inputs and scoring references before running the model."""
import copy
import hashlib
import json
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from real_gates import OUT, save
import numpy as np
import pllm_gemma3n_licensed as model
import pllm_gemma_run as driver
from panel_scores import score_pair

roster=json.loads((here/'g3-roster.json').read_bytes())['heldout']
plans={}
for mode in ('sft','rotate90','rotation_reference','rotation_plus90','query'):
    scenes,items=driver.cases(OUT,'test',mode)
    plans[mode]=scenes,{(sid,qi):q for sid,qi,q in items}
selected={sid for group in roster.values() for sid,qi in group}
store=model.RotationStore('test',{sid:plans['sft'][0][sid] for sid in selected})
rotated=copy.copy(store)
rotated.E=np.load(OUT/'controls/emb-test-rot90.npy',mmap_mode='r')
rotated.index=json.loads((OUT/'controls/index-test-rot90.json').read_bytes())
both={mode:driver.rotation.Inputs(OUT,'test',mode,store) for mode in driver.rotation.PAIR}
results={}
for task,group in roster.items():
    hints=[]
    for i,(sid,qi) in enumerate(group):
        normal=plans['sft'][1][sid,qi]
        mono=store.eval_mono(sid)
        clean=store.spatial(sid)
        donor=store.spatial(group[1-i][0])
        assert clean.shape==donor.shape==(188,256) and (clean!=donor).any() and (clean!=clean.flip(0)).any()
        if task=='T4':
            first=both['rotation_reference'].spatial(sid,qi,mono)
            plus=both['rotation_plus90'].spatial(sid,qi,mono)
            a,b=(plans[k][1][sid,qi] for k in driver.rotation.PAIR)
            assert a['answer']==b['answer'] and a['user']!=b['user']
            assert normal['answer']!=plans['query'][1][sid,qi]['answer']
        else:
            first,plus=clean,rotated.spatial(sid)
            a,b=normal,plans['rotate90'][1][sid,qi]
            assert a['answer']!=b['answer']
        assert (first!=plus).any()
        hints.append(dict(id=sid,qa=qi,mono=hashlib.sha256(mono.tobytes()).hexdigest(),
                          nominal=hashlib.sha256(clean.numpy().tobytes()).hexdigest(),
                          rotated=hashlib.sha256(plus.numpy().tobytes()).hexdigest()))
    # Perfect synthetic answers check both scoring interfaces, without computing model scores.
    truth=plans['sft'][0]
    control=[dict(id=sid,qa=qi,task=task,reference=plans['sft'][1][sid,qi]['answer'],
                  category=plans['sft'][1][sid,qi].get('category'),prediction=plans['sft'][1][sid,qi]['answer']) for sid,qi in group]
    validation=score_pair(control,{r['id']:truth[r['id']] for r in control})
    assert validation['verified_common_fields']>0
    results[task]=hints
save('g3-panel-check.json',results)
