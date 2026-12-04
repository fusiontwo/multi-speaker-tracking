"""Independent NIST md-eval check of real UEM time contributions, including simultaneous speakers."""
import re,subprocess
from collections import defaultdict
from study import *
dst=out(12);folder=dst/'md_eval';folder.mkdir(exist_ok=True)
md=Path.home()/'speech-official-XyMSS1/src/diarizen/dscore/scorelib/md-eval-22.pl'
obs=pd.read_csv(dst/'per_meeting.csv')
routing=dst/'routing_per_meeting.csv'
if routing.exists():
    routes=pd.read_csv(routing).rename(columns={'policy':'model'})
    candidate=routes[routes.model.isin(['uniform_sv','acoustic_margin'])].copy()
    candidate=candidate[[ (dst/'routed_tracks'/(r.method+'_'+r.model)/(r.meeting_id+'.json')).exists() for r in candidate.itertuples() ]] if len(candidate) else candidate
    obs=pd.concat([obs,candidate],ignore_index=True)
raw=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
recs={r['meeting_id']:r for r in json.loads((dst/'recordings.json').read_text())}
def rttm(mid,spans):
    by=defaultdict(list)
    a,b=recs[mid]['start'],recs[mid]['end']
    for x,y,s in spans:
        l,h=max(a,float(x)),min(b,float(y))
        if h>l and s:by[str(s)].append((l,h))
    txt=[]
    for s,ss in sorted(by.items()):
        merged=[]
        for l,h in sorted(ss):
            if merged and l<=merged[-1][1]:merged[-1][1]=max(h,merged[-1][1])
            else:merged.append([l,h])
        for l,h in merged:txt.append(f'SPEAKER {mid} 1 {l:.7f} {h-l:.7f} <NA> <NA> {s} <NA> <NA>\n')
    return ''.join(txt)
labels={'reference':'SCORED SPEAKER TIME','miss':'MISSED SPEAKER TIME','false_alarm':'FALARM SPEAKER TIME','confusion':'SPEAKER ERROR TIME'}
results=[]
for (method,model),g in obs.groupby(['method','model']):
    name=method+'_'+model; ref=[];hyp=[];uem=[]
    for mid in g.meeting_id:
        a,b=recs[mid]['start'],recs[mid]['end'];t=raw[(raw.meeting_id==mid)&raw.speaker_alias.notna()]
        ref.append(rttm(mid,zip(t.start_time,t.end_time,t.speaker_alias)))
        fn=dst/('diarizen_native' if method=='diarizen_native' else method+'_predictions')/(mid+'.json')
        field='speaker' if method=='diarizen_native' else model
        if model in ('acoustic_margin','uniform_sv'):
            track=dst/'routed_tracks'/(method+'_'+model)/(mid+'.json')
            spans=json.loads(track.read_text())
        else:
            spans=[(r['a'],r['b'],r[field]) for r in json.loads(fn.read_text())]
        hyp.append(rttm(mid,spans))
        uem.append(f'{mid} 1 {a:.7f} {b:.7f}\n')
    paths=[folder/(name+suf) for suf in ['.ref.rttm','.hyp.rttm','.uem']]
    for p,lines in zip(paths,[ref,hyp,uem]):p.write_text(''.join(lines))
    output=subprocess.run(['perl',str(md),'-c','0','-r',str(paths[0]),'-s',str(paths[1]),'-u',str(paths[2])],capture_output=True,text=True,check=True)
    text=output.stdout;(folder/(name+'.txt')).write_text(text+'\n'+output.stderr)
    for field,label in labels.items():
        hits=re.findall(re.escape(label)+r'\s*=\s*([0-9.]+)',text)
        if not hits:raise ValueError((label,text[-1100:]))
        external=float(hits[-1]);local=g[field].sum()
        results.append(dict(method=method,model=model,n_meetings=len(g),term=field,study_seconds=local,md_eval_seconds=external,delta=local-external))
x=pd.DataFrame(results);csv(x,dst/'md_eval_check.csv')
print(x.groupby('term').delta.agg(['min','max']).to_string())
