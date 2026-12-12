from study import *
dst=out(12);d=aligned();recs=json.loads((dst/'recordings.json').read_text())
profiles=pd.read_csv(ROOT/'manifests/L/enrollment.csv')
panel=[]
# Preselect complete recordings, so timing errors and false alarms stay in the denominator.
sample=[]
for split,k in [('dev_set',1),('eval_set',2)]:
    sample+=sorted(d.loc[d.split==split,'meeting_id'].unique(),key=lambda mid:keyhash(SEED,'end-to-end L',mid))[:k]
for mid in sample:
    rec=next(v for v in recs if v['meeting_id']==mid);profile={s:list(g.text) for s,g in profiles[profiles.meeting_id==mid].groupby('speaker')}
    f=dst/'asr'/(mid+'.json')
    if not f.exists():continue
    asr=json.loads(f.read_text());actual=[w for v in asr for w in v.get('words',[])]
    gt=json.loads(next((ROOT/'data').glob('*/*/*/MTG/'+mid+'/gt_transcription.json')).read_text())
    oracle=sorted([[w[1],w[2],w[0]] for r in gt for w in r.get('word_timing',[])])
    for method in ['webrtc','asr','diarizen']:
        fp=dst/method/(mid+'.json')
        if not fp.exists():continue
        seg=json.loads(fp.read_text())
        for condition,words in [('asr_text',actual),('oracle_text',oracle)]:
            history=[]
            for j,v in enumerate(seg):
                text=' '.join(w.strip() for a,b,w in words if v['a']<=(a+b)/2<v['b']).strip()
                panel.append(dict(condition=method+'_'+condition,meeting_id=mid,utterance_id=f's{j:05d}',profile=profile,history=[tx for end,tx in history if end<=v['a']][-10:],text=text,start_time=v['a'],end_time=v['b']))
                history.append((v['b'],text))
dump(panel,dst/'language_requests.json');dump(dict(meetings=sample,rows=len(panel),status='Complete detector streams scored separately; regeneration adds only newly available recordings'),dst/'language_panel.json')
