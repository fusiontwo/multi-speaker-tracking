from study import *
from common.evaluation.diarization import score
from meeteval.wer.wer.cp import cp_word_error_rate
from whisper_like import EnglishTextNormalizer
dst=out(12);records=json.loads((dst/'recordings.json').read_text());norm=EnglishTextNormalizer()
master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv',keep_default_na=False)
summary=[];recall=[];coverage=[]
methods=['oracle_activity','webrtc','asr','diarizen']
for rec in records:
    mid=rec['meeting_id'];a,b=rec['start'],rec['end']
    g=master[(master.meeting_id==mid)&(master.end_time>a)&(master.start_time<b)&(master.duration>0)]
    ref=[(r.start_time,r.end_time,r.speaker_alias) for r in g.itertuples()]
    src=next((ROOT/'data').glob('*/*/*/MTG/'+mid+'/gt_transcription.json'))
    labels=dict(zip(g.speaker_id,g.speaker_alias))
    refwords=[]
    for r in json.loads(src.read_text()):
        if r['speaker_id'] in labels:
            refwords.extend((float(w[1]),float(w[2]),w[0],labels[r['speaker_id']]) for w in r.get('word_timing',[]) if a<=(float(w[1])+float(w[2]))/2<b)
    refwords.sort();rw={}
    for _,__,word,person in refwords:rw.setdefault(person,[]).append(word)
    asrfile=dst/'asr'/(mid+'.json')
    words=[w for q in json.loads(asrfile.read_text()) for w in q.get('words',[])] if asrfile.exists() else None
    for method in methods+['diarizen_native']:
        is_native=method=='diarizen_native'
        fn=dst/(method if is_native else method+'_predictions')/(mid+'.json')
        if not fn.exists():continue
        pred=json.loads(fn.read_text())
        for model in (['Diarizen'] if is_native else ['Spatial','Acoustic']):
            field='speaker' if is_native else model
            hyp=[(v['a'],v['b'],v[field]) for v in pred if v[field]]
            time,rep=score(ref,hyp,a,b)
            row=dict(method=method,model=model,meeting_id=mid,uem=b-a,segments=len(pred),**time)
            for who,(good,alltime) in rep.items():recall.append(dict(method=method,model=model,meeting_id=mid,speaker=who,matched_seconds=good,reference_seconds=alltime))
            for typ,grp in [('short',g[g.duration<=.75]),('other',g[g.duration>.75])]:
                seen=0
                for r in grp.itertuples():
                    spans=sorted((max(a,r.start_time,x),min(b,r.end_time,y)) for x,y,_ in hyp if min(b,r.end_time,y)>max(a,r.start_time,x))
                    end=max(a,r.start_time);total=0
                    for l,h in spans:total+=max(0,h-max(end,l));end=max(end,h)
                    seen+=total>=(min(b,r.end_time)-max(a,r.start_time))*.5
                coverage.append(dict(method=method,model=model,meeting_id=mid,group=typ,n=len(grp),detected_half=seen))
            if words is not None and not is_native:
                hw={}
                for l,h,word in words:
                    match=[q for x,y,q in hyp if x<=(l+h)/2<y]
                    if match:hw.setdefault(match[0],[]).append(word)
                rr={s:norm(' '.join(t)) for s,t in rw.items()};hh={s:norm(' '.join(t)) for s,t in hw.items()}
                if rr:
                    result=cp_word_error_rate(rr,hh,reference_sort=False,hypothesis_sort=False)
                    row.update(cp_errors=result.errors,reference_words=result.length)
            summary.append(row)
tab=pd.DataFrame(summary);csv(tab,dst/'per_meeting.csv');csv(pd.DataFrame(recall),dst/'speaker_recall.csv');csv(pd.DataFrame(coverage),dst/'detection_coverage.csv')
rows=[]
for (name,model),g in tab.groupby(['method','model']):
    m=dict(method=name,model=model,n_meetings=len(g),reference_seconds=g.reference.sum(),uem_seconds=g.uem.sum(),segments=g.segments.sum())
    for col in ['der_seconds','miss','false_alarm','confusion']:
        rate,lo,hi=cluster(g,g[col],g.reference);m[col+'_pct']=rate;m[col+'_low']=lo;m[col+'_high']=hi
    cp=g.dropna(subset=['reference_words']) if 'reference_words' in g else g.iloc[:0]
    m['asr_cpwer']=100*cp.cp_errors.sum()/cp.reference_words.sum() if len(cp) and cp.reference_words.sum()>0 else np.nan;m['cpwer_meetings']=len(cp)
    m['overlap_reference_seconds']=g.overlap.sum();m['overlap_detected_seconds']=g.overlap_detected.sum()
    rows.append(m)
csv(pd.DataFrame(rows),dst/'summary.csv')
dump(dict(status='PARTIAL',expected_samples=len(records),processed_samples=tab.meeting_id.nunique(),failed_samples=0,verification_status='Exact continuous-time UEM overlap/FA/Miss/confusion with meeting mapping; physical reference intervals and ASR token streams',blocker='',next_action='Complete all detector/attribution combinations and score held-out language panel'),dst/'main_status.json')
