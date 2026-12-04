"""Measure actual same-utterance ECAPA embedding stability under length and position changes."""
import csv,json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
from common.data_adapters.audio_features import Voice,load,unit,np
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');dst=Path(__file__).resolve().parents[1]/'results'/rid/'stability';dst.mkdir(exist_ok=True)
src=root/'acoustic-only/results/details.jsonl'
full={(r['meeting_id'],r['utterance_id']):unit(np.array(r['embedding'])) for r in map(json.loads,src.read_text().splitlines())}
with (root/'manifests/V/evaluation.csv').open() as f:rows=list(csv.DictReader(f))
net=Voice()
for mid in sorted({r['meeting_id'] for r in rows}):
    target=dst/(mid+'.csv')
    if target.exists():continue
    records=[]
    for r in (r for r in rows if r['meeting_id']==mid):
        u=r['utterance_id'];x=load([root/'data'/r['channel']],r['start_time'],r['end_time'])[:,0];base=full[mid,u]
        def embed(w):
            if len(w)<1024:w=np.pad(w,(0,1024-len(w)))
            return unit(net(w))
        a,b=embed(x[:len(x)//2]),embed(x[len(x)//2:])
        records.append(dict(meeting_id=mid,utterance_id=u,kind='half',seconds=len(x)/32000,position='both',cosine_to_full=float((a@base+b@base)/2),between_positions=float(a@b)))
        if len(x)>=64000:
            for seconds in [.25,.5,.75,1,2,4]:
                size=round(seconds*16000)
                vecs=[embed(x[start:start+size]) for start in [0,(len(x)-size)//2,len(x)-size]]
                between=float(np.mean([vecs[0]@vecs[1],vecs[0]@vecs[2],vecs[1]@vecs[2]]))
                records.append(dict(meeting_id=mid,utterance_id=u,kind='crop',seconds=seconds,position='three',cosine_to_full=float(np.mean([v@base for v in vecs])),between_positions=between))
    stage=target.with_suffix('.partial')
    with stage.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    stage.replace(target)
print('completed meetings',len(list(dst.glob('*.csv'))))
