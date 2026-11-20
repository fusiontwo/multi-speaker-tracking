import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.metrics import errors
rows=[]
for s in json.loads((R/'data/lexical_scenes.json').read_text()):
 for method in ['lexical_gss','lexical_dicow']:
  d=json.loads((R/f'results/{method}/{s["id"]}.json').read_text());rs=sorted({u['speaker'] for u in s['references']});hs=sorted(d['streams']);ref=[' '.join(u['text'] for u in sorted(s['references'],key=lambda u:u['start']) if u['speaker']==sp) for sp in rs];hyp=[' '.join(u['text'] for u in sorted(d['streams'][sp],key=lambda u:u['start'])) for sp in hs];n=max(len(ref),len(hyp));ref+=['']*(n-len(ref));hyp+=['']*(n-len(hyp));e=[[errors(a,b) for b in hyp] for a in ref];cost=np.array([[q['substitutions']+q['deletions']+q['insertions'] for q in row] for row in e]);a,b=linear_sum_assignment(cost);nw=sum(errors(t,'')['n_words'] for t in ref);rows.append(dict(scene=s['id'],method=method,errors=int(cost[a,b].sum()),n_words=nw,cpwer=float(cost[a,b].sum()/nw),seconds=d['seconds'],references=len(s['references'])))
summary={}
for method in ['lexical_gss','lexical_dicow']:
 rr=[r for r in rows if r['method']==method];summary[method]=dict(cpwer=sum(r['errors'] for r in rr)/sum(r['n_words'] for r in rr),errors=sum(r['errors'] for r in rr),n_words=sum(r['n_words'] for r in rr),seconds=sum(r['seconds'] for r in rr),references=sum(r['references'] for r in rr))
(R/'results/lexical_comparison.json').write_text(json.dumps(dict(rows=rows,summary=summary,protocol='Common boundary-clean waveforms; alignment-free cpWER; original frozen predicted diarization shared; no per-utterance DiCoW missing-speech statistic.'),indent=2));print(json.dumps(summary,indent=2))
