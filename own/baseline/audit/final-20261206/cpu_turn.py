"""Alternate pending SPATEX development panels and short, changed-record MSDWild batches."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
since=1796541311

def next_worker(available):
    completed=list((HERE/'spx-dev').glob('*/*/*.json'))
    pending=[p for p in (HERE/'spx-endpoints').glob('*/*/*.pt')
             if not (HERE/'spx-dev'/p.relative_to(HERE/'spx-endpoints')).with_suffix('.json').is_file()]
    community=list((HERE/'community').glob('*.json'))
    candidates=[]
    if pending:
        candidates.append(('fixed-shared-objective',max((p.stat().st_mtime for p in completed),default=0)))
    if not (HERE/'community-exhausted.json').exists():
        candidates.append(('c2',max((p.stat().st_mtime for p in community),default=0)))
    history=[json.loads(s) for s in (HERE.parent/'completion-20261203/resources/bounded-events.jsonl').read_bytes().splitlines()]
    for name,_ in sorted(candidates,key=lambda v:v[1]):
        prior=max((r.get('peak',0) for r in history if r['name']==name and r['at']>=since),default=0)
        if available-prior>=36*2**30:return name
    return None
