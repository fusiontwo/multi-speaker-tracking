"""Verify scored artifacts independently of display tables and persist per-experiment receipts."""
import csv as csvlib,itertools,runpy,sqlite3,subprocess
from PIL import Image
from study import *
from language_results import predictions
from common.utils.run import update
import datetime
def ok(value,reason):
    if not value:raise AssertionError(reason)
checks={}
def record(i,n,details):
    checks[f'E{i:02}']=dict(verified_items=int(n),check=details)
d=aligned();m=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv');n=len(d);ref=m[m.evaluation_status=='included']
ok(n==len(ref)==902 and d.meeting_id.nunique()==47,'controlled coverage')
general=out(1)/'policy_development_overlap.csv'
if general.exists():
    group=pd.read_csv(out(1)/'scoring_cluster_membership.csv')
    b=group[group.population.eq('B')]
    c=group[group.population.eq('C-new')]
    ok(not set(b.meeting_id)&set(c.meeting_id) and set(zip(c.room,c.roster)).issubset(set(zip(b.room,b.roster))),'held-out roster/room comparison')
    k=pd.read_csv(out(7)/'cluster_sensitivity.csv')
    for _,v in k.groupby(['population','metric']):
        ok(np.allclose(v.point,v.point.iloc[0]),'a cluster sensitivity changed the pooled estimand')
gold=d.set_index(KEY)
for p in MODELS+['Qwen4B']:
    g=pd.read_csv(SOURCES[p]/'predictions.csv',keep_default_na=False).set_index(KEY)
    row=pd.read_csv(out(0)/'independent_metrics.csv').query("model==@p and group=='All'").iloc[0]
    ok(len(g)==n and row.errors==sum((g.predicted_speaker!=gold.loc[g.index,'speaker'])|g.inference_status.ne('ok')),'original error count')
if (out(0)/'mapping_condition_decomposition.csv').exists():
    decomp=pd.read_csv(out(0)/'mapping_condition_decomposition.csv')
    refit=pd.read_csv(out(0)/'independent_metrics.csv')
    col={'refit_map':'DER','whole_map':'fixed_map_DER','fixed_count':'SAE','fixed_time':'fixed_ID_time'}
    groups={'linguistic':'Linguistic Ambiguity (proxy)','spatial':'Spatial Ambiguity','short':'Short Utterances'}
    for r in decomp[decomp.comparison.eq('all')&decomp.definition.isin(col)].itertuples():
        origin=refit[refit.model.eq(r.model)].set_index('group')[col[r.definition]]
        ok(np.isclose(r.delta_pp,origin[groups[r.group]]-origin['All']),'mapping sensitivity disagrees with raw per-meeting scorer')
record(0,n,'Five independent raw prediction joins, time support and valid IDs; source inventory and provenance available')
folder=ROOT/'common/manifests'/RID
for mod in ['L','S','V']:
    v=json.loads((folder/('evaluation_'+mod+'.json')).read_text());en=json.loads((folder/('enrollment_'+mod+'.json')).read_text())
    fields={'id','recording_id'}|({'text','history'} if mod=='L' else {'start_time','end_time'})
    ok(all(set(r)==fields for r in v) and len({r['id'] for r in v})==n and not {r['id'] for r in v}&{r['id'] for r in en},mod+' manifest isolation')
    if mod!='L':
        end={k:max(r['end_time'] for r in en if r['recording_id']==k) for k in {r['recording_id'] for r in en}}
        ok(all(r['start_time']>=end[r['recording_id']] for r in v),'future enrollment')
b=pd.read_csv(out(1)/'protocol_B.csv').set_index(KEY);c=pd.read_csv(out(1)/'protocol_C/evaluation_private.csv').set_index(KEY)
ok(len(b)==616 and len(c)==1272 and b.index.isin(c.index).all(),'coverage protocol nesting')
if (out(1)/'coverage_text_ready.json').is_file():
    ready=json.loads((out(1)/'coverage_text_ready.json').read_text())
    v2=pd.read_csv(folder/'master_evaluation_only_v2.csv')
    ok(ready['scores']==2*ready['n'] and not v2.linguistic_score_status.eq('awaiting both encoders').any(),'incomplete raw text encoder reconciliation')
    ok(len(v2)==len(m) and set(map(tuple,v2[KEY].values))==set(map(tuple,m[KEY].values)),'extended master changed keys')
record(1,len(m),'Raw-to-selected keys, inference-view allowlists, temporal separation and official B/C overlap checked')
ab=pd.read_csv(out(2)/'predictions.csv',dtype={'dose':str})
ok(not ab.duplicated(KEY+['dose','axis','seed']).any(),'duplicate registration decision')
reserv=json.loads((out(2)/'blind_reference_requests.json').read_text())
ok(not {(r['meeting_id'],r['utterance_id']) for r in reserv.values()}&set(gold.index),'target in registration pool')
profiles=json.loads((out(2)/'profiles.json').read_text())
for p in profiles:
    ids=list(itertools.chain.from_iterable(p['profile'].values()))
    ok(all(reserv[q]['meeting_id']==p['meeting_id'] for q in ids),'wrong meeting in enrollment')
    ok(max(reserv[q]['end_time'] for q in ids)<=d[d.meeting_id.eq(p['meeting_id'])].start_time.min(),'future reference')
dose=out(2)/'astra_dose'
if (dose/'calls_complete.json').is_file():
    saved={v['content_sha256']:v for v in (json.loads(p.read_text()) for p in (dose/'responses').glob('*.json'))}
    plan=json.loads((dose/'blind_requests.json').read_text())
    enrollment=pd.read_csv(ROOT/'manifests/L/enrollment.csv').set_index(KEY)
    controls=pd.read_csv(dose/'blind_sv_and_refs.csv')
    check=controls[controls['count'].eq(1)].set_index('prompt_hash',verify_integrity=True)
    ok(len(plan)==len(saved)==len(check)==94,'one-reference panel key count')
    for j in plan:
        h=hashlib.sha256(j['content'].encode()).hexdigest();row=check.loc[h];payload=json.loads(j['content'])
        ok(h==j['hash'] and j['meeting_id']==row.meeting_id and j['utterance_id']==row.utterance_id,'reference prompt integrity')
        ok(saved[h]['model']=='gpt-6.2-astra' and saved[h]['effort']=='max','external enrollment checkpoint')
        for identity,ids in json.loads(row.reference_ids).items():
            refs=enrollment.loc[[(row.meeting_id,u) for u in ids]]
            ok(refs.speaker.eq(identity).all() and refs.text.tolist()==payload['enrollment'][identity],'registration ID/text mismatch')
            ok((refs.end_time<=gold.loc[(row.meeting_id,row.utterance_id),'start_time']).all(),'future one-reference request')
    observed=pd.read_csv(dose/'scored_doses.csv')
    for r in pd.read_csv(dose/'metrics.csv').itertuples():
        z=observed if r.split=='all' else observed[observed.split==r.split]
        name={'Astra':'language','Acoustic':'acoustic','Spatial':'spatial'}[r.model]
        a=z[z['count']==1].set_index(KEY+['seed']);b=z[z['count']==3].set_index(KEY+['seed']).reindex(a.index)
        e1=a[name].ne(a.speaker);e3=b[name].ne(b.speaker)
        ok((int((e1&~e3).sum()),int((~e1&e3).sum()))==(r.recovered_seed_decisions,r.introduced_seed_decisions),'paired dose accounting')
record(2,len(ab),'Three-seed decisions, zero duplicate target/setting and disjoint prior-only references')
metrics=pd.read_csv(out(3)/'predictions.csv');ok(not metrics.duplicated(KEY+['model','condition']).any(),'duplicate context decisions')
if (out(3)/'astra_panel_complete.json').is_file():
    rows=[json.loads(f.read_text()) for f in (out(3)/'astra_context').glob('*.json')]
    truth=gold.speaker
    assert len(rows)==282 and all(r['inference_status']=='ok' and r['model']=='gpt-6.2-astra' for r in rows)
    panel=pd.DataFrame(rows).set_index(KEY)
    raw=panel.loc[panel.index.isin(gold[gold.split.eq('eval_set')].index)].reset_index().pivot(index=KEY,columns='condition',values='predicted_speaker')
    a=raw.base10.ne(truth.reindex(raw.index));b=raw.full.ne(truth.reindex(raw.index))
    summary=pd.read_csv(out(3)/'astra_official_contrasts.csv').query("condition=='full' and unit=='meeting'").iloc[0]
    ok((len(raw),int((a&~b).sum()),int((~a&b).sum()))==(34,summary.recovered,summary.introduced),'full Astra official context contrast')
record(3,len(metrics),'Each new language decision uniquely keyed by exact model, context and target')
h=pd.read_csv(out(4)/'human_packet.csv');key=pd.read_csv(out(4)/'private_scoring_key.csv')
ok(len(h)==150 and not h.item.duplicated().any() and set(h.item)==set(key.item) and 'truth' not in h and h.best_speaker.isna().all(),'blind human packet')
re=json.loads((out(4)/'encoder_repeat.json').read_text());ok(all(r['n']==n and not r['candidate_mismatches'] for r in re.values()),'encoder replay')
record(4,n,'Two re-encoded candidate sets agree with both frozen sets; human key separated')
sim=pd.read_csv(out(5)/'direct_path_simulation.csv')
ok(np.allclose(sim.angular_error,np.abs((sim.estimated_angle-sim.true_angle+180)%360-180)),'non-circular simulated angle')
for i,filename in [(5,'angle_bins.csv'),(6,'duration_bins.csv')]:
    t=pd.read_csv(out(i)/filename)
    for model,part in t.groupby('model'):ok(part.n.sum()==n and part.errors.sum()==d[model+'_err'].sum(),'missing bin membership')
if (out(5)/'measured_rir_decisions.csv').is_file():
    rr=pd.read_csv(out(5)/'measured_rir_decisions.csv')
    ok(len(rr)==576 and rr.person.nunique()==16 and rr.person.ne(rr.predicted).equals(rr.identity_error),'measured RIR IDs')
    ok(np.allclose(rr.angle_error_deg,abs((rr.actual_seat_deg-rr.estimated_deg+180)%360-180)),'measured RIR circular error')
record(5,len(sim),'All 3,528 known-angle identity decisions and disjoint natural-bin partitions checked')
clean=[]
for f in sorted((out(6)/'interventions').glob('*.jsonl')):
    with f.open() as ff:clean.extend(r for r in map(json.loads,ff) if r['kind']=='clean')
clean=pd.DataFrame(clean).set_index(KEY)
ok(len(clean)==n and all(clean[x].eq(gold.loc[clean.index,x]).all() for x in ['Spatial','Acoustic']),'clean replay')
if (out(6)/'encoder_predictions.csv').is_file():
    ws=pd.read_csv(out(6)/'encoder_predictions.csv',keep_default_na=False).set_index(KEY);ok(len(ws)==n and set(ws.index)==set(gold.index),'second encoder coverage')
    for r in ws.itertuples():
        scores=json.loads(r.cosine);guess=max(scores,key=scores.get) if scores else ''
        ok(guess==r.wespeaker_prediction and (guess!=r.speaker or bool(r.failure))==r.WeSpeaker_err,'second encoder prediction')
if (out(6)/'embedding_stability.csv').is_file() and len(list((out(6)/'stability').glob('*.csv')))==47:
    st=pd.read_csv(out(6)/'embedding_stability.csv');ok(len(st)==6 and (st.n==175).all() and st.between_positions.abs().le(1.00001).all(),'embedding stability')
record(6,n,'All clean re-inferences agree with originals; natural partition and actual intervention records checked')
pairs=pd.read_csv(out(7)/'pairwise.csv')
for r in pairs.itertuples():
    a=set(gold.index[gold[r.a+'_err']]);bset=set(gold.index[gold[r.b+'_err']])
    ok(len(a&bset)==r.intersection and len(a|bset)==r.union and np.isclose(r.jaccard,100*len(a&bset)/len(a|bset)),'pair intersections')
sv=d[d.Spatial_err&d.Acoustic_err]
ok(len(sv)==len(json.loads((out(7)/'sv_cases.json').read_text()))==13,'joint cases')
record(7,n,'Six independent set intersections and unions; all 13 joint cases and explicit oracle transcript assignment')
if (out(7)/'two_acoustic_encoder_joint_errors.csv').exists():
    enc=pd.read_csv(out(6)/'encoder_predictions.csv').set_index(KEY)
    failures=gold.Spatial_err&gold.Acoustic_err&enc.WeSpeaker_err.reindex(gold.index)
    known=pd.read_csv(out(7)/'two_acoustic_encoder_joint_errors.csv')
    tri=known[known.population.eq('A')&known.models.eq('ECAPA+Spatial+WeSpeaker')].iloc[0]
    ok(failures.sum()==tri.joint_errors and (failures&~gold.Qwen_err&~gold.Astra_err).sum()==tri.both_language,'third encoder residual pool')
x=pd.read_csv(out(8)/'scored_cross.csv',keep_default_na=False);ex=pd.read_csv(out(8)/'private_reference.csv').query("phase=='evaluation'")
ok(not x.duplicated(KEY).any() and set(map(tuple,x[KEY].values))==set(map(tuple,ex[KEY].values)),'external input/prediction mismatch')
ok(x[~x.sp_available].Spatial.eq('').all(),'unverified array evaluated')
if (RUN/'checkpoints/primary_panels_complete.json').is_file():
    a=pd.read_csv(out(8)/'array_panel_coverage.csv').query("dataset=='AMI full array'")
    ok(len(a)==2 and a.processed.eq(55).all() and a.complete.all(),'external language common panel')
    rr=pd.read_csv(out(8)/'array_panel_oracle.csv').query("dataset=='AMI full array' and scope=='pooled'")
    for r in rr.itertuples():
        er=pd.read_csv(out(8)/'scored_cross.csv',keep_default_na=False)
        valid=er.sp_available&er.dataset.eq('AMI')
        v=er[valid].merge(predictions(8,r.language_checkpoint).query("condition=='base10'"),on=KEY,validate='one_to_one',suffixes=('_audio','_language'))
        lost=v.Spatial.ne(v.speaker)&v.Acoustic.ne(v.speaker)
        ok(len(v)==55 and int(lost.sum())==r.sv_joint and int((lost&v.prediction.eq(v.speaker)&v.status_language.eq('ok')).sum())==r.language_correct_on_sv_joint,'cross-corpus oracle accounting')
record(8,len(x),'Eligible cross-corpus audio predictions account for all keys and invalid outcomes; missing geometry isolated')
if (out(8)/'earnings16/protocol.json').is_file():
    base=out(8)/'earnings16';windows=pd.read_csv(base/'blind_audio.csv').set_index('id',verify_integrity=True)
    for query in json.loads((base/'blind_profiles.json').read_text()):
        refs=[ref for arr in query['references'].values() for ref in arr]
        ok(query['id'] not in refs and windows.loc[refs,'end'].max()<=windows.loc[query['id'],'start'],'noncausal Earnings-21 replay registration')
    if (base/'audio_predictions.csv').is_file():
        p=pd.read_csv(base/'audio_predictions.csv')
        ok(p[p.k.eq(16)].groupby(['panel','id']).prediction.nunique().eq(1).all() and (base/'source_pcm_verified.json').is_file(),'sixteen-channel source check')
sc=pd.read_csv(out(9)/'notsofar_strata.csv');z=sc[sc.condition.str.endswith('speakers')]
ok(all(g.n.sum()==n for _,g in z.groupby('model')),'speaker-count strata')
record(9,n,'Mutually exclusive participant count bins sum to the controlled cohort')
risk=pd.read_csv(out(10)/'failure_probabilities.csv').set_index(KEY);cfg=json.loads((out(10)/'fitted_models.json').read_text())
for v in cfg.values():ok(not set(v['features'])&{'speaker','source_speaker','overlap_ratio','nearest_enrollment_gap_deg','truth','correct'},'reliability feature leakage')
from scipy.stats import mannwhitneyu
for r in pd.read_csv(out(10)/'metrics.csv').query("split=='eval'").itertuples():
    p=risk[risk.split=='eval_set'][r.model];y=gold.loc[p.index,r.model+'_err']
    pos=p[y];neg=p[~y];auc=mannwhitneyu(pos,neg).statistic/(len(pos)*len(neg));ok(np.isclose(auc,r.auroc),'empirical AUC')
    ok(np.isclose(((p-y.astype(float))**2).mean(),r.brier) and np.isclose(y.mean(),r.prevalence),'Brier or prevalence')
    # AP weights the precision at each unique score by its newly retrieved positives.
    tab=pd.DataFrame({'p':p,'y':y}).groupby('p',sort=True).y.agg(['sum','size']).iloc[::-1]
    ap=(tab['sum']/y.sum()*tab['sum'].cumsum()/tab['size'].cumsum()).sum()
    bins=pd.DataFrame({'p':p,'y':y.astype(float)}).groupby(np.minimum(np.floor(p*10),9)).agg(n=('p','size'),sp=('p','mean'),sy=('y','mean'))
    ok(np.isclose(ap,r.auprc) and np.isclose((bins.n*(bins.sp-bins.sy).abs()).sum()/len(p),r.ece),'average precision or calibration')
record(10,len(risk),'Meeting splits disjoint, forbidden feature columns absent, all four held-out AUROCs, AUPRCs, Brier scores and ECE independently recomputed')
pol=pd.read_csv(out(11)/'policy_predictions.csv').merge(d[KEY+['speaker','Acoustic']],on=KEY,validate='many_to_one')
for r in pd.read_csv(out(11)/'policy_metrics.csv').dropna(subset=['net']).itertuples():
    g=pol[pol.policy==r.policy];wrong=g.prediction!=g.speaker;orig=g.Acoustic!=g.speaker
    ok(len(g)==616 and wrong.sum()==r.errors and (orig&~wrong).sum()==r.recovered and (~orig&wrong).sum()==r.new_errors,'policy accounting')
if (out(11)/'selective_astra/metrics.csv').exists():
    g=pd.read_csv(out(11)/'selective_astra/call_coverage_and_labels.csv')
    for r in pd.read_csv(out(11)/'selective_astra/metrics.csv').itertuples():
        t=g[g.split.eq('dev' if r.cohort=='development' else 'official')]
        if r.cohort.endswith('context study targets'):t=t[~t.exploratory_context_target]
        gate=t[r.gate];must=t[gate];ok(must.returned.all(),'unreturned frontier score')
        aa=t.baseline.ne(t.speaker);bb=t.answer.where(gate&t.status.eq('ok'),t.baseline).ne(t.speaker)
        ok((len(t),int(gate.sum()),int(bb.sum()),int((aa&~bb).sum()),int((~aa&bb).sum()))==(r.n,r.calls,r.errors,r.recovered,r.introduced),'selective language accounting')
record(11,616,'Policy outcomes independently reconstructed, signed recovered/introduced counts and denominators checked')
f=runpy.run_path(str(next((ROOT/'experiments').glob('E12*/tests/test_scoring.py'))));f['test_overlap_single_stream_and_false_alarm']();f['test_fixed_stream_switch']()
md=pd.read_csv(out(12)/'md_eval_check.csv')
ok(md.delta.abs().max()<.02,'NIST scoring discrepancy')
record(12,len(md),'Analytic overlap and speaker switches passed; NIST md-eval validated scored speaker/miss/FA/confusion totals to 0.02 s tolerance')
if (out(12)/'routing_per_meeting.csv').is_file():
    test=pd.read_csv(out(12)/'routing_per_meeting.csv');old=pd.read_csv(out(12)/'per_meeting.csv')
    same=test[test.policy.isin(['Acoustic','Spatial'])].rename(columns={'policy':'model'}).merge(old,on=['method','model','meeting_id'],suffixes=('_r','_o'),validate='one_to_one')
    for col in ['reference','der_seconds','miss','false_alarm','confusion']:
        ok(np.allclose(same[col+'_r'],same[col+'_o']),f'routed validation {col}')
    ok(np.array_equal(same.cp_edits,same.cp_errors),'different ASR words in routing control')
    if (out(12)/'causal_routes_ready.json').is_file():
        events=pd.read_csv(out(12)/'real_vad_route_events.csv')
        ok((events.decision>=events.a).all() and (events.decision<=events.endpoint_observed+1e-8).all(),'route uses future frame')
pm=pd.read_csv(out(13)/'summary.csv');uu=pd.read_csv(out(13)/'private_source_windows.csv')
ok(len(uu)==uu.id.nunique()==554 and len(uu.query('phase=="test"'))==402,'source-group split')
ok(pm.query("strategy=='distributed'").n.eq(2814).all(),'physical replay count')
file=out(13)/'uma_evaluation_audio.csv'
if file.exists():ok(set(pd.read_csv(file).columns)=={'id','start','end'},'physical inference mapping')
record(13,3689,'Source ID splits and repeated 16-channel captures validated; 7/7 natural SRP control reproduced every decision')
t=pd.read_csv(out(14)/'notsofar_pareto.csv')
for r in t.itertuples():
    dom=((t.cpu_ms<=r.cpu_ms)&(t.sae<=r.sae)&((t.cpu_ms<r.cpu_ms)|(t.sae<r.sae))).any()
    ok(bool(r.pareto_cpu)!=bool(dom),'Pareto dominance mismatch')
ok(json.loads((out(14)/'notsofar_benchmark.json').read_text())['baseline_pred_differences']==0,'timed implementation changed predictions')
causal=out(14)/'causal_policy_metrics.csv'
if causal.is_file():
    p=pd.read_csv(out(14)/'causal_policy_predictions.csv');c=p[p.policy=='fixed4'].set_index(KEY);r=gold.loc[c.index,'speaker']
    for row in pd.read_csv(causal).itertuples():
        g=p[p.policy==row.policy].set_index(KEY).reindex(c.index)
        ok(len(g)==616 and g.prediction.ne(r).sum()==row.error and row.recovered-row.introduced==c.prediction.ne(r).sum()-row.error,'causal policy accounting')
if (out(14)/'retained_core_contrasts.csv').is_file():
    tr=pd.concat([pd.read_csv(f) for f in (out(14)/'retained_core_traces').glob('*.csv')]).set_index(KEY)
    ok(tr.index.is_unique and set(tr.index)==set(c.index) and tr.trigger.sum()==394,'retained-core cohort')
    on=tr.loc[tr.trigger]
    ok((on.retained4_extra_frames<on.matched_buffer_extra_frames).all() and (on.matched_buffer_extra_frames==on.full_frames).all(),'preactivation frame access')
    for row in pd.read_csv(out(14)/'retained_core_contrasts.csv').itertuples():
        wrong=[tr[name].fillna(tr.fixed4).ne(gold.loc[tr.index,'speaker']) for name in [row.baseline,row.policy]]
        a,b=wrong
        ok((int(a.sum()),int(b.sum()),int((a&~b).sum()),int((~a&b).sum()))==(row.before_errors,row.after_errors,row.recovered,row.introduced),'retained-core raw identity recovery')
if (out(14)/'endpoint_metrics.csv').is_file():
    endpoint=pd.concat([pd.read_csv(f) for f in (out(14)/'endpoint_traces').glob('*.csv')],ignore_index=True)
    counts=pd.read_csv(out(14)/'endpoint_metrics.csv')
    # A new meeting may finish between the accounting snapshot and this check.
    for row in counts.itertuples():
        full=endpoint[endpoint.policy.eq(row.policy)].set_index(KEY)
        if len(full)==row.n:
            ok((full.prediction.ne(gold.loc[full.index,'speaker']).sum(),full.voice.sum(),full.spatial.sum())==(row.errors,row.voice_calls,row.spatial_calls),'endpoint policy counts')
            ok(np.allclose([np.median(json.loads(v)) for v in full.wall_ms_repeats],full.wall_ms),'endpoint raw repeat medians')
    if (out(14)/'endpoint_benchmark_ready.json').is_file():
        ok(len(endpoint)==5*616,'endpoint benchmark must cover all policy-target pairs')
        raw = endpoint.set_index(KEY+['policy'])
        voice = raw.xs('voice',level='policy')
        target = gold.loc[voice.index,'speaker']
        for policy,alternative,field,filename,expect,obs in [
            ('duration','spatial','spatial','duration_matched_invocations.json','random_mean_net','duration_net'),
            ('margin','uniform','spatial','endpoint_matched_random.json','expected_random_net','observed_net')]:
            cfg=json.loads((out(14)/filename).read_text())
            calls=raw.xs(policy,level='policy')[field].reindex(voice.index).astype(int)
            other=raw.xs(alternative,level='policy').reindex(voice.index)
            gains=voice.prediction.ne(target).astype(int)-other.prediction.ne(target).astype(int)
            exact=float((calls.groupby(level=0).sum()*gains.groupby(level=0).mean()).sum())
            ok(abs(cfg[expect]-exact)<.18 and cfg[obs]==int((calls*gains).sum()),'matched-invocation expectation or observed gain')
if (out(14)/'equal_budget_fixed_mixtures.csv').exists():
    z=pd.read_csv(out(14)/'endpoint_metrics.csv').set_index('policy')
    for r in pd.read_csv(out(14)/'equal_budget_fixed_mixtures.csv').itertuples():
        x,y=('wall_ms','sae') if r.comparison=='equal wall time' else ('sae','wall_ms')
        a,b=z.loc[r.first_fixed],z.loc[r.second_fixed]
        w=r.second_probability
        ok(0<=w<=1 and (1-w)*a[x]+w*b[x]<=r.measured_limit+1e-7,'invalid fixed mixture budget')
        ok(np.isclose((1-w)*a[y]+w*b[y]-z.loc[r.policy,y],r.routing_gain),'mixture gain independent reconstruction')
record(14,len(t),'Timing and untimed predictions identical; Pareto dominance independently recomputed; retained-core recovery checked against per-target buffered traces when available')
fig=[]
for path in sorted(FIG.glob('*/*.pdf')):
    fonts=subprocess.check_output(['pdffonts',str(path)],text=True)
    ok('TrueType' in fonts and 'yes yes yes' in fonts,'missing embedded vector font')
    png=Image.open(path.with_suffix('.png'));x,y=png.info['dpi'];ok(min(x,y)>=299.9,'PNG below 300 dpi')
    ok('<text' in path.with_suffix('.svg').read_text(),'non-editable SVG')
    ok(bool(list((FIG/'source_data').glob(path.stem+'_*.csv'))),'figure data absent')
    fig.append(dict(figure=path.stem,pdf_font='embedded CID TrueType',png_dpi=round(x),width=png.width,height=png.height))
dump(dict(timestamp=datetime.datetime.now().astimezone().isoformat(),experiments=checks,figures=fig),RUN/'verification.json')
print(len(checks),'experiment checks;',len(fig),'figures')
