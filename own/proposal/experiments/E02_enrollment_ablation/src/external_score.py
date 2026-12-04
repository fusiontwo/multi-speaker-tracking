import sqlite3
from study import *
from language_results import predictions
dst=out(2)/'external';p=dst/'features.sqlite'
if not p.is_file():raise SystemExit(0)
with sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True) as db:
    features={(m,u):(np.frombuffer(v,np.float32) if v is not None else None,a,ok) for m,u,v,a,ok in db.execute('select * from features')}
records=json.loads((out(8)/'recordings.json').read_text());rows=[]
for q in json.loads((dst/'profiles.json').read_text()):
    mid,u=q['meeting_id'],q['utterance_id'];ref=q['profile'];keys=[(mid,v) for arr in ref.values() for v in arr]+[(mid,u)]
    if not all(k in features for k in keys):continue
    valid=all(features[k][2]=='ok' for k in keys);voice={};space={}
    if valid:
        target,doa,_=features[mid,u]
        for s,arr in ref.items():
            center=np.mean([features[mid,v][0] for v in arr],axis=0);voice[s]=float(target@center/max(np.linalg.norm(center),1e-12))
            if records[mid]['array']:
                angles=np.deg2rad([features[mid,v][1] for v in arr]);rep=np.rad2deg(np.angle(np.exp(1j*angles).mean()));space[s]=abs((doa-rep+180)%360-180)
    rows.append({k:v for k,v in q.items() if k!='profile'}|dict(Acoustic=max(voice,key=voice.get) if voice else '',Spatial=min(space,key=space.get) if space else '',array=records[mid]['array'],valid=valid))
g=pd.DataFrame(rows)
if g.empty:raise SystemExit(0)
gold=pd.read_csv(out(8)/'private_reference.csv').query("phase=='evaluation'")
g=g.merge(gold[KEY+['speaker']],on=KEY,validate='many_to_one')
l=predictions(2);g=g.merge(l[KEY+['condition','prediction','status','source','prompt_hash']],on=KEY+['condition'],how='left',validate='one_to_one')
csv(g,dst/'scored.csv');data=[]
for (ds,n),frame in g.groupby(['dataset','dose']):
    for m in ['Acoustic','Spatial','Qwen']:
        t=frame if m=='Acoustic' else (frame[frame.array] if m=='Spatial' else frame[frame.status.notna()])
        if not len(t):continue
        err=t.prediction.ne(t.speaker)|t.status.ne('ok') if m=='Qwen' else t[m].ne(t.speaker)
        by=t.assign(err=err).groupby(KEY).err.mean().reset_index();rate,lo,hi=cluster(by,by.err,np.ones(len(by)))
        data.append(dict(dataset=ds,dose=n,model=m,n=len(by),meetings=by.meeting_id.nunique(),seed_decisions=len(t),sae=rate,low=lo,high=hi))
csv(pd.DataFrame(data),dst/'metrics.csv')
