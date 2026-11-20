import json
from pathlib import Path
import numpy as np
from run_baselines import score
R=Path(__file__).resolve().parents[1];rows=[];allwords=[]
for s in json.loads((R/'data/scenes.json').read_text()):
 p=R/f'results/dicow_v2/{s["id"]}.json';d=json.loads(p.read_text())
 assert all(0<=w['start']<=w['end']<=s['duration']+.1 for w in d['words'])
 for sp in {w['speaker'] for w in d['words']}:
  ww=[w for w in d['words'] if w['speaker']==sp];assert all(a['start']<=b['start'] for a,b in zip(ww,ww[1:]))
 q=score(s,d['diar'],d['words']);d['evaluation']=q;p.write_text(json.dumps(d,indent=2));rows.append(d)
refs=[u for d in rows for u in d['evaluation']['rows']]
out=dict(model='BUT-FIT/DiCoW_v3_3_large',n=245,success=sum(u['success'] for u in refs),empty=sum(u['empty'] for u in refs),segmentation_miss=sum(u['coverage']<.5 for u in refs),cpwer=sum(d['evaluation']['cpwer']['total_errors'] for d in rows)/sum(d['evaluation']['cpwer']['n_words'] for d in rows),seconds=sum(d['seconds'] for d in rows),peak_cuda_bytes=max(d['peak_cuda_bytes'] for d in rows),asr_beam=1,input_channels=1,limitations=['Greedy decoding, single channel; not official best-recipe reproduction.','Compatibility changes expose attention and fallback token slice metadata; native attention-aligned word timing validated for ordering/range, not human timing accuracy.','Evaluation UEM shared with other baselines; timing-alignment differences can affect boundary and utterance matching.','Context/window selection identical; no GT enters inference.'])
(R/'results/dicow_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
