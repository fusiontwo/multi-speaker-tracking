"""Independent DER/JER checks against pinned dscore and NIST md-eval code.
Synthetic fixtures validate scoring code only; they are never dataset results.
"""
from pathlib import Path
import sys,json,subprocess,re
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,'vendor/dscore')
from evaluation.metrics import diarization
from evaluation.intervals import by_speaker,intersect,duration
from scorelib.metrics import jer

def turns(a,prefix):
 out=[]
 for s in range(a.shape[1]):
  start=None
  for t in range(a.shape[0]+1):
   active=t<a.shape[0] and a[t,s]
   if active and start is None:start=t*.25
   if not active and start is not None:out.append(dict(speaker=prefix+str(s),start=start,end=t*.25));start=None
 return out

def main():
 out=Path('results/logs/scorer_parity');out.mkdir(exist_ok=True);rng=np.random.default_rng(2026);results=[]
 for i in range(8):
  ar=rng.random((32,3))<.4;ah=ar[:,[2,0,1]].copy();ah^=rng.random(ah.shape)<.2
  ref=turns(ar,'r');hyp=turns(ah,'h')
  folder=out/f'fixture_{i}';folder.mkdir(exist_ok=True)
  for name,data in [('ref',ref),('hyp',hyp)]:
   (folder/f'{name}.rttm').write_text('\n'.join(f"SPEAKER fixture 1 {u['start']:.6f} {u['end']-u['start']:.6f} <NA> <NA> {u['speaker']} <NA> <NA>" for u in data)+'\n')
  (folder/'eval.uem').write_text('fixture 1 0.0 8.0\n')
  for collar in [0.,.1]:
   for skip in [False,True]:
    cmd=['perl','vendor/dscore/scorelib/md-eval-22.pl','-af','-r',str(folder/'ref.rttm'),'-s',str(folder/'hyp.rttm'),'-u',str(folder/'eval.uem'),'-c',str(collar)]+(['-1'] if skip else [])
    p=subprocess.run(cmd,text=True,capture_output=True,check=True);(folder/f'mdeval_c{collar}_skip{skip}.txt').write_text(p.stdout+'\n'+p.stderr)
    ours=diarization(ref,hyp,[[0,8]],collar,skip)
    def extract(key):return float(re.findall(key+r' =\s*([\d.]+)',p.stdout)[-1])
    theirs={k:extract(v) for k,v in [('reference_speaker_seconds','SCORED SPEAKER TIME'),('miss_seconds','MISSED SPEAKER TIME'),('false_alarm_seconds','FALARM SPEAKER TIME'),('confusion_seconds','SPEAKER ERROR TIME')]}
    errors={k:abs(ours[k]-v) for k,v in theirs.items()}
    r=by_speaker(ref,ours['scored_uem']);h=by_speaker(hyp,ours['scored_uem']);r={k:v for k,v in r.items() if v};h={k:v for k,v in h.items() if v}
    cm=np.array([[duration(intersect(x,y)) for y in h.values()] for x in r.values()]);_,j=jer({'f':np.array([duration(x) for x in r.values()])},{'f':np.array([duration(x) for x in h.values()])},{'f':cm})
    errors['JER']=abs(ours['JER']-j/100)
    results.append(dict(fixture=i,collar=collar,skip_overlap=skip,errors={k:float(v) for k,v in errors.items()},pass_=bool(max(errors.values())<1e-5)))
 (out/'summary.json').write_text(json.dumps(results,indent=2));print('Passed',sum(r['pass_'] for r in results),'of',len(results),'fixture/configuration comparisons')
 if not all(r['pass_'] for r in results):raise AssertionError('Scoring parity discrepancy: inspect retained comparison records')
if __name__=='__main__':main()
