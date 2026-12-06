"""Write a condition-level decision as soon as both complete installations have been rescored."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import hypotheses

def paired_launcher_verdict(tails,numeric):
    if set(tails)!={'a','b'}:
        return 'paired last-target comparison pending','INCONCLUSIVE'
    if any(not row['identical'] for row in tails.values()):
        return 'paired last-target changes archived singleton output','INCONCLUSIVE'
    return 'last-target segments identical in A and B',numeric

def refresh(only=None):
    with (ROOT/'research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv').open() as f:
        conditions={r['condition_id']:r for r in csv.DictReader(f) if r['metric']=='tcpWER_percent'}
    result={}
    for mode,cid in [('oracle','dicow-a2a6e52b97f9fa67'),('diar','dicow-c345fc3ce0ad1d38')]:
        if only is not None and only != mode:
            continue
        cond=conditions[cid]
        paper=float(cond['paper'])
        tolerance=float(cond['allowed_tolerance'])
        arms={}
        per=[]
        bindings=[]
        for side in ('a','b'):
            name=f'nsf-{mode}-{side}.json'
            path=HERE/name
            speaker=HERE/'speakers'/name
            if not path.is_file() or not speaker.is_file():
                break
            row=json.loads(path.read_bytes())
            attribution=json.loads(speaker.read_bytes())
            if not row['verified'] or row['sessions']!=160 or attribution['sessions']!=160 or attribution['foreign']:
                raise ValueError(f'Failure of independent scoring or speaker binding at {name}')
            assert row['receipt_sha256']==attribution['receipt_sha256'] and len(row['per_session'])==160
            exact=Decimal(100)*row['counts']['errors']/row['counts']['length']
            gap=abs(exact-Decimal(cond['paper']))
            arms[side]=dict(tcpwer=row['tcpwer'],counts=row['counts'],paper_difference_points=str(gap),
                            in_tolerance=gap<=Decimal(cond['allowed_tolerance']),
                            unmatched_speaker_sessions=len(attribution['silent_or_unemitted']),
                            scores_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            speaker_receipt_sha256=hashlib.sha256(speaker.read_bytes()).hexdigest())
            per.append(row['per_session'])
            bindings.append(row['receipt_sha256'])
        if len(arms)!=2:
            continue
        assert set(per[0])==set(per[1]) and cond['in_approved_model_scope']=='0'
        assert arms['a']['counts']['length']==arms['b']['counts']['length']
        numeric='NUMERICALLY MATCHED BUT NOT PROMOTED' if all(a['in_tolerance'] for a in arms.values()) else 'PAPER-FAITHFUL / MISMATCH'
        verdict=numeric
        launcher='all natural speaker pairs unchanged'
        if mode=='diar':
            tail_path=HERE/'tail/results.json'
            tails=json.loads(tail_path.read_bytes()) if tail_path.exists() else {}
            launcher,verdict=paired_launcher_verdict(tails,numeric)
        if mode=='diar' and (HERE/'recovery/verified/nsf-diar-b.json').exists():
            hypotheses.BOUND=HERE/'recovery/verified'
        comparison=hypotheses.compare(mode,bindings)
        if comparison['equal_meetings']['reference_identical']!=160:
            verdict='INCONCLUSIVE'
        result[cid]=dict(mode=mode,paper_tcpwer=paper,model_card_tcpwer=None if mode=='oracle' else 26.6,
                         equal_hypothesis_meetings=comparison['equal_meetings'],
                         model_card_scope='Small-SC DiariZen',tolerance_points=tolerance,arms=arms,
                         sessions_with_different_error_counts=sum(per[0][sid]['errors']!=per[1][sid]['errors'] for sid in per[0]),
                         same_host_independent_software=True,
                         direct_numeric_status=numeric,launcher_check=launcher,status=verdict,strict_change=False)
    if result:
        path=HERE/'nsf-decisions.json'
        if only is not None and path.is_file():
            result = {**json.loads(path.read_bytes()), **result}
        tmp=path.with_suffix('.pending')
        tmp.write_text(json.dumps(result,indent=2)+'\n')
        tmp.replace(path)
    return result

if __name__=='__main__':
    refresh()
