"""Wake on a new worker event or on the reporting boundary."""
import json,sys,time
from datetime import datetime
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/'completion-20261203'
root=here.parents[1]
paths=[src/'resources/bounded-events.jsonl',here/'g1-work.path',here/'g1-result.json',src/'variable/gpu-factorial.json',
       src/'variable/stages.json',src/'variable/full-precision.json',src/'gemma/counterfactual-result.json',
       src/'nemotron/chunk-result.json',src/'phasecoder/replay/cursor.json',src/'spatex/single/matched-result.json',
       root/'.artifacts/outputs/phasecoder-llm-20261202/gemma-runs/fixed-question/training-cuda/progress.json',
       src/'community/august-full.json',root/'audit/diarizen-v2-followup/full-meeting/L_R003S03C02/stages.json']
def snapshot():
    return [p.stat().st_mtime_ns if p.exists() else None for p in paths]
a=snapshot()
end=min(time.time()+int(sys.argv[1]),datetime.fromisoformat('2026-12-05T12:00:00+09:00').timestamp())
while time.time()<end:
    time.sleep(min(5,end-time.time()))
    b=snapshot()
    if b!=a:
        print([str(p) for p,x,y in zip(paths,a,b) if x!=y],flush=True);break
