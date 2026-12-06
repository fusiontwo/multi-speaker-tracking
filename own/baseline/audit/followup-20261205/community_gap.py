"""Compare the completed 490-file August score with the fixed-clustering intervention."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
source=here.parent/'completion-20261203/community'
root=here.parents[1]
read=lambda path:json.loads(path.read_bytes())
full=read(source/'august-full.json')
assert full['recordings']==490
native=full['native']
keys=('confusion','missed detection','false alarm')
den=native['total']
roster=root/'.artifacts/outputs/community-benchmark-msdwild/native-details'
current=sorted(Path(full['receipts']).glob('[0-9]*.json'))
assert len(current)==490
def errors(row):
    return sum(row[k] for k in keys)
delta={}; release_error=0;release_total=0
for path in current:
    old=read(roster/path.name)['components'];new=read(path)['components']
    release_error+=errors(old);release_total+=old['total']
    assert abs(old['total']-new['total'])<1e-6
    delta[path.stem]=errors(old)-errors(new)
assert abs(release_total-den)<1e-5
rows=read(source/'assignment.json')['rows']
controlled=0
residual={}
for uid,r in rows.items():
    d=errors(r['components']['release'])-errors(r['components']['august'])
    residual[uid]=delta[uid]-d
    controlled+=d
result=dict(release_der=100*release_error/den,august_der=full['DER'],paper_der=22.8,
            release_minus_august_pp=100*sum(delta.values())/den,remaining_gap_pp=full['DER']-22.8,
            controlled_four_assignment_pp=100*controlled/den,
            remaining_unattributed_pp=100*(sum(delta.values())-controlled)/den,
            four_control_residual_seconds=residual,
            controlled_files={u:dict(unassigned=r['active_unassigned'],frames_changed=r['different_frames_after_global_mapping']) for u,r in rows.items()},
            independent_disagreements=full['disagreement'],scored=full['recordings'])
path=here/'community-gap.json';tmp=path.with_suffix('.pending')
tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
