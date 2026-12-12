"""Compare the same generated reply against its own and its crossed spatial reference."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'recipes/phasecoder_llm_20261202'))
import pllm_common as common

def spatial_error(task,prediction,reference):
    if task in ('T1','T3'):
        p=common.parse_fields(prediction)
        r=common.parse_fields(reference)
        errors=[]
        for slot in (1,2):
            key=('azimuth_degrees',slot)
            if isinstance(r.get(key),float):
                if not isinstance(p.get(key),float):
                    return None
                errors.append(abs((p[key]-r[key]+180)%360-180))
            elif isinstance(p.get(key),float):
                return None
        return sum(errors)/len(errors) if errors else None
    if task=='T2':
        words=common.norm_text(prediction).split()
        return int(not words or words[0]!=reference.strip())
    def words(text):
        text=text.strip().strip('`').strip()
        if '[' in text:
            text=text.split('[',1)[1].split(']',1)[0]
        text=common.norm_text(text)
        return [] if text=='none' else text.split()
    hyp,ref=words(prediction),words(reference)
    if not ref:
        return float(bool(hyp))
    prev=list(range(len(hyp)+1))
    for i,word in enumerate(ref,1):
        cur=[i]
        for j,pred in enumerate(hyp,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(word!=pred)))
        prev=cur
    return prev[-1]/len(ref)

def pair(task,a,b):
    matrix=[[spatial_error(task,me['prediction'],target['reference']) for target in (a,b)] for me in (a,b)]
    defined=all(v is not None for row in matrix for v in row)
    matched=defined and matrix[0][0]<matrix[0][1] and matrix[1][1]<matrix[1][0]
    return dict(own_and_crossed=matrix,strictly_prefers_own_on_both=matched,all_required_fields=defined)

def build(directory,roster):
    result={}
    for task,keys in roster.items():
        cases=[]
        for sid,qi in keys:
            modes=['sft','zero','temporal','different_spatial','rotation_reference','rotation_plus90']
            if task=='T4':
                modes.append('query')
            outputs={mode:json.loads((directory/f'{mode}-{sid}-{qi}.json').read_bytes()) for mode in modes}
            nominal=outputs['sft']
            assert len({r['mono_sha256'] for r in outputs.values()})==1 and all(r['task']==task for r in outputs.values())
            a,b=(outputs[k] for k in (('sft','query') if task=='T4' else ('rotation_reference','rotation_plus90')))
            assert a['reference']!=b['reference']
            relation=pair(task,a,b)
            controls={k:dict(error_to_nominal=spatial_error(task,outputs[k]['prediction'],nominal['reference']),
                    prediction_text_changed=outputs[k]['prediction']!=nominal['prediction']) for k in ('sft','zero','temporal','different_spatial')}
            row=dict(id=sid,qa=qi,expected_change=relation,controls=controls)
            if task=='T4':
                ra,rb=(outputs[k] for k in ('rotation_reference','rotation_plus90'))
                assert ra['reference']==rb['reference'] and ra['user']!=rb['user']
                row['joint_rotation_errors']=[spatial_error(task,r['prediction'],r['reference']) for r in (ra,rb)]
            cases.append(row)
        result[task]=cases
    return result

def main():
    dispatch=HERE/'kv/held-dispatch.json'
    if dispatch.is_file() and '--completed-panel' not in sys.argv:
        job=json.loads(dispatch.read_bytes())['unit']
        while subprocess.run(['systemctl','--user','--quiet','is-active',job]).returncode==0:
            time.sleep(30)
    directory=HERE/'g3-predictions'
    roster=json.loads((HERE/'g3-roster.json').read_bytes())['heldout']
    scores=json.loads((HERE/'g3-scores.json').read_bytes())
    assert len(scores)==7 and all(v['verified_common_fields']>0 for v in scores.values())
    tasks=build(directory,roster)
    all_relations=all(r['expected_change']['strictly_prefers_own_on_both'] for group in tasks.values() for r in group)
    result=dict(cases=tasks,all_eight_expected_changes=all_relations,
                status=('PHYSICAL RELATIONS OBSERVED; REVIEW CONTROLS AND T4 INVARIANCE' if all_relations else
                        'G3 FUNCTIONAL GATE NOT ESTABLISHED'),official_sft_measured_cells=0)
    tmp=HERE/'g3-verdict.tmp'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(HERE/'g3-verdict.json')

if __name__=='__main__':
    main()
