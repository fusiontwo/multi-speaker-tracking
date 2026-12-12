"""Collect completion counts and checkpoint pointers without rereading model or prediction payloads."""
import json, shutil, subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
here=Path(__file__).resolve().parent
root=here.parents[1]
src=here.parent/'completion-20261203'
art=(root/'.artifacts').resolve()
out=art/'outputs'
def load(p,default=None):
    return json.loads(p.read_bytes()) if p.is_file() else default
def counts(p,pattern):
    return sum(1 for _ in p.glob(pattern))
gdir=out/'phasecoder-llm-20261202/gemma-runs/fixed-question/training-cuda'
g4=load(gdir/'progress.json',{})
g6root=src/'phasecoder/replay'
g6=load(g6root/'cursor.json',{})
g7root=out/'spatex-fixed4-single-radial-20261203/matched-supervision'
g7={}
for arm in ('single','paired','corrected'):
    folders=[p.parent for p in (g7root/arm).glob('*/progress.json')]
    checkpoints=[dict(path=str(p/'checkpoint.pt'),**load(p/'progress.json')) for p in folders]
    g7[arm]=max(checkpoints,key=lambda row: row['global_step'],default={})
adir=root/'audit/diarizen-v2-followup/full-meeting'
order=load(adir/'preregistration.json')['run_order']
c1={}
for uid in order:
    if (adir/uid/'stages.json').is_file():
        rows=[load(adir/uid/s/'score.json') for s in ('release','comparison')]
        c1[uid]=dict(rttm_equal=rows[0]['rttm_sha256']==rows[1]['rttm_sha256'],DER=[r['DER_percent'] for r in rows])
c2=out/'community-published-msdwild-20261203/august'
am=load(src/'community/august-full.json')
c2summary=None
if am:
    panel=load(src/'community/assignment.json')['rows']
    diff=sum(row['components']['release'][k]-row['components']['august'][k] for row in panel.values() for k in ('missed detection','confusion','false alarm'))
    c2summary=dict(der=am['DER'],gap_from_paper=am['DER']-22.8,net_movement_from_release=23.416193-am['DER'],
                   four_controlled_files_contribution_pp=100*diff/am['native']['total'],independent_disagreements=am['disagreement'])
g1=load(here/'g1-result.json')
g3=load(src/'variable/full-precision.json')
g5=load(src/'nemotron/chunk-result.json',{})
h='/proc/meminfo'
mem=next(l for l in Path(h).read_text().splitlines() if l.startswith('MemAvailable:'))
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
snap=dict(KST=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),disk_bytes=shutil.disk_usage(root).free,mem=mem,psi=Path('/proc/pressure/memory').read_text(),cuda=gpu.stdout.strip(),
    G1=dict(batches=counts(out/'dicow-nsf-b-token-recovery/tokens','[0-9]*.json'),result=g1),
    G3=g3,G4=dict(updates=g4.get('completed',0),progress=g4,checkpoint=str(gdir/'resume.pt') if (gdir/'resume.pt').exists() else None,paired=load(src/'gemma/counterfactual-result.json'),g3=[load(p) for p in (src/'gemma/g3-after-paired').glob('*/g3-verdict.json')]),
    G5=dict(boundary=g5.get('first_observed_module_boundary'),operation=g5.get('first_operation'),matched=g5.get('archive_matched')),
    G6=dict(step=g6.get('step',0),checkpoint=str(g6root/g6['state']) if g6 else None,events=g6.get('events'),last=g6.get('history',[{}])[-1],interventions=load(g6root/'components/loss.json')),
    G7=g7,matched=load(src/'spatex/single/matched-result.json'),C1=c1,pooled=load(adir/'complete.json'),C2=dict(count=counts(c2,'[0-9]*.json'),summary=c2summary))
dest=here/'end-state.json'
tmp=dest.with_suffix('.pending')
tmp.write_text(json.dumps(snap,ensure_ascii=False,indent=1));tmp.replace(dest)
