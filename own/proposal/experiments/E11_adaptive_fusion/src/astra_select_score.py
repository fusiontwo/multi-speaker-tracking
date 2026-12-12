"""Score a runnable selection policy only after all its required calls return."""
from pathlib import Path
import hashlib,json
from study import KEY,aligned,cluster,csv,dump,mapped,np,out,pd

dst=out(11)/'selective_astra'
if not (dst/'blind_requests.json').is_file():raise SystemExit(0)
jobs=json.loads((dst/'blind_requests.json').read_text());raw=[]
for j in jobs:
    p=dst/'responses'/(j['condition']+'_'+j['meeting_id']+'_'+j['utterance_id']+'.json')
    if not p.is_file():continue
    r=json.loads(p.read_text())
    assert r['content_sha256']==j['hash']==hashlib.sha256(j['content'].encode()).hexdigest()
    rr=dict(meeting_id=j['meeting_id'],utterance_id=j['utterance_id'],condition=j['condition'],answer=r['predicted_speaker'],status=r['inference_status'],
            service_s=r['inference_time'],tokens=r['token_usage']['inputTokens'],candidate_coverage=None,prior_turns=j['prior_turns'],
            reused=bool(r.get('reused_from')),raw_response_file=str(p))
    assert r['model']=='gpt-6.2-astra' and r['effort']=='max' and ((r['predicted_speaker'] in j['roster'])==(r['inference_status']=='ok'))
    raw.append(rr)
cols=KEY+['condition','answer','status','service_s','tokens','candidate_coverage','prior_turns','reused','raw_response_file']
responses=pd.DataFrame(raw,columns=cols)
assert not responses.duplicated(KEY+['condition']).any()
truth=aligned();gold=truth.set_index(KEY)
g=pd.read_csv(dst/'blind_gate.csv').merge(truth[KEY+['speaker','duration']],on=KEY,validate='one_to_one')
scores=pd.read_csv(out(11)/'policy_predictions.csv');base=scores[scores.policy.eq('SV uniform')].set_index(KEY)
check=g[g.split.eq('official')].set_index(KEY).reindex(base.index)
assert len(check)==616 and check.baseline.eq(base.prediction).all()
g=g.merge(responses[responses.condition.eq('sv_two_full')],on=KEY,how='left',validate='one_to_one')
initial=json.loads((out(3)/'astra_panel_complete.json').read_text())
previous=pd.read_csv(out(3)/'predictions.csv').query("model=='Astra' and condition=='base10' and split=='eval_set'")
g['exploratory_context_target']=pd.MultiIndex.from_frame(g[KEY]).isin(pd.MultiIndex.from_frame(previous[KEY]))
g['truth_in_top2']=[s in json.loads(rr) for s,rr in zip(g.speaker,g.top2)]
g['returned']=g.status.notna()
g['selected_label']=g.answer.where(g.status.eq('ok'),g.baseline)
csv(g,dst/'call_coverage_and_labels.csv')
metrics=[];counts=[]
for cohort,t in [('development',g[g.split.eq('dev')]),('official',g[g.split.eq('official')]),
                 ('official excluding 34 context study targets',g[g.split.eq('official')&~g.exploratory_context_target])]:
    for gate in ['disagree','uncertain_disagreement']:
        use=t[gate];needed=t[use];left=use&~t.returned
        counts.append(dict(cohort=cohort,gate=gate,targets=len(t),required_calls=int(use.sum()),returned=int(needed.returned.sum()),
                           invalid=int((needed.returned&needed.status.ne('ok')).sum()),closed_roster_truth_included=int(needed.truth_in_top2.sum()),
                           candidates_requested=len(needed)*2,complete=int(not left.any())))
        if left.any():continue
        chosen=t.selected_label.where(use,t.baseline);basebad=t.baseline.ne(t.speaker);err=chosen.ne(t.speaker)
        gain,lo,hi=cluster(t,basebad.astype(int)-err.astype(int),np.ones(len(t)))
        dur=t.assign(H=chosen,H_ok=True);der=100*sum(h.loc[~mapped(h,'H'),'duration'].sum() for _,h in dur.groupby('meeting_id'))/t.duration.sum()
        from study import assignment
        changed = (basebad.astype(int)-err.astype(int))
        by_meeting = changed.groupby(t.meeting_id).sum()
        rng = np.random.default_rng(20261203)
        diffs = by_meeting[by_meeting.ne(0)].to_numpy()
        if len(diffs) <= 16:
            from itertools import product
            support=np.asarray(list(product([-1,1],repeat=len(diffs)))).reshape(2**len(diffs),len(diffs)) @ diffs
            paired_p=float(np.mean(np.abs(support)>=abs(diffs.sum())))
        else:
            support=rng.choice([-1,1],(50000,len(diffs))) @ diffs
            paired_p=float((1+np.count_nonzero(np.abs(support)>=abs(diffs.sum())))/(len(support)+1))
        full=g[g.split.eq('dev' if cohort=='development' else 'official')].copy()
        full['H']=full.selected_label.where(full[gate],full.baseline)
        full['H_ok']=True
        fixed=np.nan
        if full.loc[full[gate],'returned'].all():
            mappings={mid:assignment(h,'H') for mid,h in full.groupby('meeting_id')}
            bad=[mappings[m].get(p)!=s for m,p,s in zip(dur.meeting_id,dur.H,dur.speaker)]
            fixed=100*dur.loc[bad,'duration'].sum()/dur.duration.sum()
        diagnostics=dict(subset_refit_diagnostic=der,complete_meeting_map_error=fixed,
                         fixed_id_time_error=100*t.loc[err,'duration'].sum()/t.duration.sum(),paired_meeting_sign_p=paired_p,
                         selected_baseline_errors=int(basebad[use].sum()),selected_errors=int(err[use].sum()),
                         selected_invalid=int(needed.status.ne('ok').sum()))
        if 'excluding' in cohort:
            der=np.nan
        metrics.append(dict(**diagnostics,cohort=cohort,gate=gate,n=len(t),meetings=t.meeting_id.nunique(),calls=int(use.sum()),baseline_errors=int(basebad.sum()),
                            errors=int(err.sum()),sae=100*err.mean(),der=der,recovered=int((basebad&~err).sum()),introduced=int((~basebad&err).sum()),
                            gain=gain,low=lo,high=hi,reference_coverage=needed.truth_in_top2.mean(),service_s=needed.service_s.sum(),
                            service_median_s=needed.service_s.median(),input_tokens=needed.tokens.sum()))
csv(pd.DataFrame(counts),dst/'coverage.csv')
cols=['cohort','gate','n','meetings','calls','baseline_errors','errors','sae','der','recovered','introduced','gain','low','high','reference_coverage','service_s','service_median_s','input_tokens']
cols+=['selected_baseline_errors','selected_errors','selected_invalid','fixed_id_time_error','complete_meeting_map_error','subset_refit_diagnostic','paired_meeting_sign_p']
csv(pd.DataFrame(metrics,columns=cols),dst/'metrics.csv')
joint=truth[truth.Spatial_err&truth.Acoustic_err][KEY+['speaker','split','Astra','Qwen']]
joint=joint.merge(responses[responses.condition.eq('all_speakers_full')],on=KEY,how='left',validate='one_to_one')
joint['returned']=joint.status.notna()
joint['full_correct']=joint.answer.eq(joint.speaker)&joint.status.eq('ok')
joint['archived_ten_correct']=joint.Astra.eq(joint.speaker)
csv(joint,dst/'thirteen_scoring_only.csv')
if joint.returned.all():
    dump(dict(n=len(joint),full_correct=int(joint.full_correct.sum()),ten_correct=int(joint.archived_ten_correct.sum()),
              gained=int((joint.full_correct&~joint.archived_ten_correct).sum()),lost=int((~joint.full_correct&joint.archived_ten_correct).sum()),
              either_language_full_or_qwen=int((joint.full_correct|joint.Qwen.eq(joint.speaker)).sum()),
              comparison='Only the 13 outcome-selected joint failures. Full fresh Astra vs archived 10-turn Astra; service noise can contribute. Case diagnostic, not an inference gate.'),
         dst/'thirteen_summary.json')
if joint.returned.all():
    from scipy.stats import binomtest
    ws=pd.read_csv(out(6)/'encoder_predictions.csv')[KEY+['WeSpeaker_err']]
    detail=joint.merge(ws,on=KEY,validate='one_to_one').merge(truth[KEY+['num_speakers']],on=KEY,validate='one_to_one')
    detail['qwen_correct']=detail.Qwen.eq(detail.speaker)
    csv(detail,dst/'thirteen_extended_context_cases.csv')
    rr=[]
    for subset,h in [('all S/V misses',detail),('also WeSpeaker miss',detail[detail.WeSpeaker_err]),
                     ('official S/V misses',detail[detail.split.eq('eval_set')]),
                     ('official also WeSpeaker miss',detail[detail.split.eq('eval_set')&detail.WeSpeaker_err])]:
        gain=h.full_correct.astype(int)-h.archived_ten_correct.astype(int);change=gain.ne(0)
        effect,lo,hi=cluster(h,gain,np.ones(len(h)))
        uniform=np.array([1.])
        for k in h.num_speakers:uniform=np.convolve(uniform,[1-1/k,1/k])
        rr.append(dict(cohort=subset,n=len(h),meetings=h.meeting_id.nunique(),short_context_correct=int(h.archived_ten_correct.sum()),
                       full_correct=int(h.full_correct.sum()),full_only_qwen=int((h.qwen_correct&~h.full_correct).sum()),
                       full_only_astra=int((~h.qwen_correct&h.full_correct).sum()),both=int((h.qwen_correct&h.full_correct).sum()),
                       neither=int((~h.qwen_correct&~h.full_correct).sum()),gain=effect,low=lo,high=hi,
                       gained=int((gain>0).sum()),lost=int((gain<0).sum()),
                       paired_exact_p=binomtest(int((gain>0).sum()),int(change.sum())).pvalue if change.any() else 1.,
                       uniform_expected=float(sum(1/h.num_speakers)),uniform_tail_p=float(uniform[int(h.full_correct.sum()):].sum()),
                       null_scope='uniform independent speaker draws given each roster; ignores turn-frequency and model tendencies'))
    csv(pd.DataFrame(rr),dst/'thirteen_context_contrasts.csv')
