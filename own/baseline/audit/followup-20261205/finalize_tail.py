"""Apply the registered launcher verdict to the new padded-side receipts only."""
from pathlib import Path
import json
import sys

parent=Path(__file__).resolve().parent.parent/'completion-20261203/dicow'
sys.path.insert(0,str(parent))
from nsf_decision import paired_launcher_verdict
full=parent/'tail/results.json'
tail=json.loads((full if full.is_file() else parent/'tail/retained-sides.json').read_bytes())
assert set(tail) and set(tail)<={'a','b'}
out=parent/'nsf-decisions.json'
decisions=json.loads(out.read_bytes())
result=decisions['dicow-c345fc3ce0ad1d38']
for side in tail.values():
    assert side['identical']==(side['old']==side['padded'])
    assert len(side['source'])==2 and len(side['companion'])==2
    if not side['identical']:
        assert side['padded_diagnostic_counts']['length']==side['old_counts']['length']
result['launcher_check'],result['status']=paired_launcher_verdict(tail,result['direct_numeric_status'])
result['observed_last_target_pairing']={
    side:dict(identical=row['identical'],session=row['session'],target=row['source'],
              segments_singleton=len(row['old']),segments_paired=len(row['padded']),
              counts_singleton=row.get('old_counts'),counts_paired=row.get('padded_diagnostic_counts'))
    for side,row in tail.items()}
result['pending_last_target_sides']=sorted({'a','b'}-set(tail))
if result['equal_hypothesis_meetings']['reference_identical']!=160:
    result['status']='INCONCLUSIVE'
assert result['strict_change'] is False
tmp=out.with_suffix('.pending')
tmp.write_text(json.dumps(decisions,indent=2)+'\n');tmp.replace(out)
