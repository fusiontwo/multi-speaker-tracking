"""Test the pre-existing duration routing rule with detector-defined boundaries on held-out meetings."""
from common.evaluation.diarization import score
from study import *
from meeteval.wer.wer.cp import cp_word_error_rate
from scipy.special import softmax
from whisper_like import EnglishTextNormalizer

dst=out(12)
cfg=json.loads((out(11)/'policy_config.json').read_text());th=cfg['duration_threshold']
master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
meta=json.loads((dst/'recordings.json').read_text())
normal=EnglishTextNormalizer()
per=[];decisions=[];endpoint=out(14)/'endpoint_config.json'
trained=json.loads(endpoint.read_text()) if endpoint.exists() else {}
for rec in meta:
    mid=rec['meeting_id'];a,b=rec['start'],rec['end']
    if mid not in cfg['eval_meetings']:continue
    truth=master[(master.meeting_id==mid)&(master.end_time>a)&(master.start_time<b)&(master.duration>0)]
    ref=[(r.start_time,r.end_time,r.speaker_alias) for r in truth.itertuples()]
    labels=dict(zip(truth.speaker_id,truth.speaker_alias))
    source=json.loads(next((ROOT/'data').glob('*/*/*/MTG/'+mid+'/gt_transcription.json')).read_text())
    lexical=sorted((float(l),float(h),w,labels[r['speaker_id']]) for r in source if r['speaker_id'] in labels for w,l,h,*_ in r.get('word_timing',[]) if a<=(l+h)/2<b)
    refwords={}
    for _,__,word,who in lexical:refwords.setdefault(who,[]).append(word)
    refwords={who:normal(' '.join(tokens)) for who,tokens in refwords.items()}
    asr=json.loads((dst/'asr'/(mid+'.json')).read_text())
    asr_words=[w for segment in asr for w in segment.get('words',[])]
    for method in ['oracle_activity','asr','webrtc','diarizen']:
        path=dst/(method+'_predictions')/(mid+'.json')
        if not path.exists():continue
        seg=json.loads(path.read_text())
        live=dst/'webrtc_causal_routes'/(mid+'.json')
        timeline=json.loads(live.read_text()) if method=='webrtc' and live.exists() else None
        if timeline is not None:assert len(seg)==len(timeline)
        routes=['Spatial' if r['b']-r['a']<=th+1e-8 else 'Acoustic' for r in seg]
        if timeline is not None:
            assert [v['route'] for v in timeline]==routes
            decisions+=[dict(meeting_id=mid,**v) for v in timeline]
        allref=sorted({a,b}|{max(a,min(b,t)) for x,y,_ in ref for t in [x,y]}|{v[k] for v in seg for k in ['a','b']})
        active=[]
        for start,end in zip(allref,allref[1:]):
            refs={s for x,y,s in ref if x<end and y>start}
            active_segments=[i for i,s in enumerate(seg) if s['a']<end and s['b']>start]
            active.append((end-start,refs,active_segments))
        def make_predictor(policy):
            return [v['Acoustic' if policy=='Acoustic' else 'Spatial' if policy=='Spatial' else routes[i]] for i,v in enumerate(seg)]
        base=make_predictor('Acoustic')
        policies={name:make_predictor(name) for name in ['Acoustic','Spatial','duration']}
        calls=dict(Acoustic=0,Spatial=len(seg),duration=routes.count('Spatial'))
        sidecar=dst/(method+'_candidate_scores')/(mid+'.json')
        if sidecar.exists() and trained:
            scores=json.loads(sidecar.read_text())
            assert len(scores)==len(seg)
            uniform=[];selected=[];requested=0
            for segment,r in zip(seg,scores):
                assert (segment['a'],segment['b'])==(r['a'],r['b'])
                if not r['cosine']:
                    uniform.append('');selected.append('');continue
                roster=sorted(r['cosine']);assert set(roster)==set(r['angular_distance'])
                c=np.array([r['cosine'][k] for k in roster])
                angle=np.array([r['angular_distance'][k] for k in roster])
                assert np.isclose(r['cosine'][segment['Acoustic']],c.max(),atol=1e-8)
                assert np.isclose(r['angular_distance'][segment['Spatial']],angle.min(),atol=1e-8)
                mix=(softmax(c/trained['voice_temp'])+softmax(-angle/trained['spatial_temp'])).argmax()
                ordered=np.sort(c);trigger=ordered[-1]-ordered[-2]<trained['margin_threshold']
                requested+=int(trigger);uniform.append(roster[mix]);selected.append(roster[mix] if trigger else segment['Acoustic'])
            policies.update(uniform_sv=uniform,acoustic_margin=selected)
            calls.update(uniform_sv=len(seg),acoustic_margin=requested)
        for policy,ids in policies.items():
            hypothesis=[(v['a'],v['b'],who) for v,who in zip(seg,ids) if who]
            if policy in ['uniform_sv','acoustic_margin']:
                folder=dst/'routed_tracks'/(method+'_'+policy);folder.mkdir(exist_ok=True,parents=True)
                dump(hypothesis,folder/(mid+'.json'))
            result,_=score(ref,hypothesis,a,b)
            words={}
            for begin,end,word in asr_words:
                identity=next((who for left,right,who in hypothesis if left<=(begin+end)/2<right),None)
                if identity:words.setdefault(identity,[]).append(word)
            hyps={who:normal(' '.join(tokens)) for who,tokens in words.items()}
            cp=cp_word_error_rate(refwords,hyps,reference_sort=False,hypothesis_sort=False)
            recovered=introduced=0.
            for span,refs,ix in active:
                previous=len(refs&{base[i] for i in ix});now=len(refs&{ids[i] for i in ix})
                recovered+=span*max(0,now-previous);introduced+=span*max(0,previous-now)
            per.append(dict(meeting_id=mid,method=method,policy=policy,segments=len(seg),spatial_calls=calls[policy],
                            causal_trace_verified=timeline is not None and policy=='duration',**result,
                            recovered_fixed_id_s=recovered,introduced_fixed_id_s=introduced,cp_edits=cp.errors,cp_reference=cp.length))
g=pd.DataFrame(per)
csv(g,dst/'routing_per_meeting.csv')
rows=[]
for method,t in g.groupby('method'):
    baseline=t[t.policy.eq('Acoustic')].set_index('meeting_id')
    for policy,v in t.groupby('policy'):
        v=v.set_index('meeting_id').sort_index();x=baseline.reindex(v.index)
        rate,lo,hi=cluster(v.reset_index(),v.der_seconds,v.reference)
        delta,dl,dh=cluster(v.reset_index(),x.der_seconds-v.der_seconds,v.reference)
        cp,cpl,cph=cluster(v.reset_index(),v.cp_edits,v.cp_reference)
        rows.append(dict(method=method,policy=policy,meetings=len(v),segments=v.segments.sum(),reference_s=v.reference.sum(),
                         der=rate,low=lo,high=hi,reduction_vs_acoustic_pp=delta,net_low=dl,net_high=dh,
                         miss_pct=100*v.miss.sum()/v.reference.sum(),fa_pct=100*v.false_alarm.sum()/v.reference.sum(),
                         confusion_pct=100*v.confusion.sum()/v.reference.sum(),fixed_recovered_s=v.recovered_fixed_id_s.sum(),
                         fixed_introduced_s=v.introduced_fixed_id_s.sum(),spatial_calls=v.spatial_calls.sum(),
                         causal_trace_meetings=v.causal_trace_verified.sum(),asr_cpwer=cp,cp_low=cpl,cp_high=cph))
csv(pd.DataFrame(rows),dst/'real_segmentation_routing.csv')
if decisions:
    t=pd.DataFrame(decisions);csv(t,dst/'real_vad_route_events.csv');rows=[]
    for route,v in t.groupby('route'):
        rows.append(dict(route=route,n=len(v),meetings=v.meeting_id.nunique(),decision_from_onset_median_s=v.delay_from_onset_s.median(),
                         decision_from_onset_p95_s=v.delay_from_onset_s.quantile(.95),endpoint_delay_median_s=v.endpoint_delay_s.median(),
                         endpoint_delay_p95_s=v.endpoint_delay_s.quantile(.95)))
    csv(pd.DataFrame(rows),dst/'real_vad_route_timing.csv')
