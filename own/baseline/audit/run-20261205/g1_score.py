"""Score the newly completed native B table and reuse the registered A decision."""
import json,sys
from pathlib import Path
root=Path.cwd()
here=root/'audit/completion-20261203/dicow'
sys.path[:0]=[str(here),str(here/'track-coverage'),str(root/'audit/dicow-direct-reaudit-20261203')]
import rescore as r
import independent, speakers, assess
from decimal import Decimal
import csv
w=Path((root/'audit/run-20261205/g1-work.path').read_text())
assert (w/'native-finished').is_file()
rt=json.loads((w/'runtime.json').read_bytes())
ref=Path(rt['inputs']['manifest'])
cuts,_=r.roster(ref,rt['inputs']['manifest_sha256'],160)
table,=w.rglob('all_session_wer.csv')
a=json.loads((here/'nsf-diar-a.json').read_bytes())
cmd=json.loads((w/'command.json').read_bytes())
rows=r.score(table,w/'decode.log',cuts,ref,r.target('nsf','diar'))
native=dict(split='nsf',stage='diar',side='b',command=[cmd[0],*cmd[2:]],executed_command=cmd,
    mask_sha256=rt['mask_sha256'],resume_adapter=cmd[1],**rows)
receipt=here/'recovery/verified/nsf-diar-b.json'
tmp=receipt.with_suffix('.pending')
tmp.write_text(json.dumps(native,indent=1));tmp.replace(receipt)
assert independent.run(receipt)
speakers.run(receipt)
speakers.BOUND=receipt.parent
assess.measure('b')
track=json.loads((here/'track-coverage/b.json').read_bytes())
assert track['tracks']==777
cond=next(c for c in csv.DictReader((root/'research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv').open()) if c['condition_id']=='dicow-c345fc3ce0ad1d38')
b=json.loads((here/'nsf-diar-b.json').read_bytes())
assert b['sessions']==160 and b['counts']==rows['counts'] and b['verified']
counts=b['counts']; rate=Decimal(100)*counts['errors']/counts['length']
tails=here/'tail/results.json'
eligible=tails.is_file() and all(v['identical'] for v in json.loads(tails.read_bytes()).values()) and set(json.loads(tails.read_bytes()))=={'a','b'}
assert cond['in_approved_model_scope']=='0'
result=dict(official=rows['counts'],independent=counts,B=float(rate),A=a['tcpwer'],delta_pp=float(rate)-a['tcpwer'],sessions=160,tracks=777,
    within_tolerance=abs(rate-Decimal(cond['paper']))<=Decimal(cond['allowed_tolerance']),paired_tail_verified=eligible,strict_change=False)
(root/'audit/run-20261205/g1-result.json').write_text(json.dumps(result,indent=2))
