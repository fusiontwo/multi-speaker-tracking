from study import *
dst=out(6);d=aligned();files=sorted((dst/'interventions').glob('*.jsonl'))
raw=pd.DataFrame(v for path in files for v in map(json.loads,path.read_text().splitlines()))
assert len(raw)==len(raw.drop_duplicates(KEY+['kind','level','rep']))
truth=d[KEY+['speaker','duration','Spatial','Acoustic']].rename(columns={'Spatial':'baseline_s','Acoustic':'baseline_v'})
z=raw.merge(truth,on=KEY,validate='many_to_one');base=z[z.kind.eq('clean')]
assert (base.Spatial==base.baseline_s).all() and (base.Acoustic==base.baseline_v).all()
entries=[]
for (kind,level),g in z.groupby(['kind','level']):
    for m,name in [('Spatial','baseline_s'),('Acoustic','baseline_v')]:
        e=g[m]!=g.speaker;ref=g[name]!=g.speaker
        rr=g.assign(error=e,base=ref,recover=ref&~e,new=e&~ref).groupby(KEY)[['error','base','recover','new']].mean().reset_index()
        rate,lo,hi=cluster(rr,rr.error,np.ones(len(rr)));diff,dlo,dhi=cluster(rr,rr.error-rr.base,np.ones(len(rr)))
        entries.append(dict(kind=kind,level=level,model=m,n=len(rr),decisions=len(g),meetings=rr.meeting_id.nunique(),failed=(g.status!='ok').sum(),sae=rate,low=lo,high=hi,uncropped_clean=100*rr.base.mean(),change_pp=diff,change_low=dlo,change_high=dhi,recovered_per_target=rr.recover.mean(),introduced_per_target=rr.new.mean()))
csv(pd.DataFrame(entries),dst/'intervention_summary.csv')
q=read_details('Acoustic');profiles=json.loads((SOURCES['Acoustic']/'enrollment.json').read_text());a=[]
for mid,ss in profiles.items():
    v={k:np.asarray(z['centroid']) for k,z in ss.items()}
    for k in v:
        samples=np.array(list(ss[k]['embedding_by_utterance'].values()));samples/=np.linalg.norm(samples,axis=1,keepdims=True)
        a.append(dict(meeting_id=mid,speaker=k,nearest_other_centroid=max(v[k]@v[j] for j in v if j!=k),within_reference_dispersion=1-np.linalg.norm(samples.mean(0))))
csv(pd.DataFrame(a),dst/'enrollment_similarity.csv')
snr=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv');snr=snr[snr.evaluation_status.eq('included')][KEY+['estimated_snr']]
from common.statistics.conditions import summarize
d=d.merge(snr,on=KEY,validate='one_to_one');bounds_s=[-np.inf,0,5,10,20,np.inf]
csv(summarize(d,{f'{a}–{b} dB':(d.estimated_snr>=a)&(d.estimated_snr<b) for a,b in zip(bounds_s,bounds_s[1:])}),dst/'natural_snr_proxy.csv')
dump(dict(status='COMPLETED' if len(base)==len(d) else 'PARTIAL',expected_samples=len(d),processed_samples=len(base),failed_samples=int((z.status!='ok').sum()),verification_status='Clean rerun matched both baseline predictions; paired crop positions collapsed inside each target before meeting bootstrap',blocker='',next_action='Inspect within-utterance contrasts, noise assumptions and natural overlap coverage'),dst/'analyze_status.json')
