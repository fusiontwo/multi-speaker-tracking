from collections import defaultdict
import sqlite3
from study import *
from common.data_adapters.audio_features import circular,distance,unit
dst=out(2);db=sqlite3.connect(dst/'reference_features.sqlite')
features={key:(angle,np.frombuffer(v,dtype='float32')) for key,angle,v in db.execute('select * from features')}
profiles=json.loads((dst/'profiles.json').read_text())
d=aligned();s=read_details('Spatial');v=read_details('Acoustic');rows=[]
for conf in profiles:
    mid=conf['meeting_id']; roster=conf['profile']
    centers={k:(circular([features[u][0] for u in ids]),unit(np.mean([features[u][1] for u in ids],axis=0))) for k,ids in roster.items()}
    for r in d[d.meeting_id==mid].itertuples():
        key=(mid,r.utterance_id);angle=s.loc[key,'doa_deg'];vec=unit(v.loc[key,'embedding'])
        a=min(centers,key=lambda k:distance(centers[k][0],angle));b=max(centers,key=lambda k:vec@centers[k][1])
        rows.append(dict(meeting_id=mid,utterance_id=r.utterance_id,axis=conf['axis'],dose=conf['dose'],seed=conf['seed'],Spatial=a,Acoustic=b))
pred=pd.DataFrame(rows);csv(pred,dst/'predictions.csv')
truth=d[KEY+['speaker']]
pred=pred.merge(truth,on=KEY,validate='many_to_one');summary=[]
for (axis,dose),g in pred.groupby(['axis','dose']):
    for m in ['Spatial','Acoustic']:
        # Pool seeds inside targets before resampling independent meetings.
        a=g.assign(error=g[m]!=g.speaker).groupby(KEY).error.mean().reset_index()
        rate,lo,hi=cluster(a,a.error,np.ones(len(a)))
        summary.append(dict(axis=axis,dose=dose,model=m,n=len(a),coverage=len(a)/len(d),sae=rate,low=lo,high=hi))
csv(pd.DataFrame(summary),dst/'sv_summary.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='S/V use the same enrollment windows for each target; seed variation included inside meeting clusters',blocker='',next_action='Pair common-coverage comparisons and run language ablations'),dst/'main_status.json')
