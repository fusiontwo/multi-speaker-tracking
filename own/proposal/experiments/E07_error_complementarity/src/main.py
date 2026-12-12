"""Independent symmetric/directed error analysis on unchanged prediction streams."""
from itertools import combinations,permutations
from scipy.stats import hypergeom
from study import *

d=aligned();target=out(7); n=len(d)
err={m:d[m+'_err'].to_numpy() for m in MODELS}
groups=list(d.groupby('meeting_id').indices.values())
rng=np.random.default_rng(SEED); pairs=[]; recovery=[]; oracle=[]
for a,b in combinations(MODELS,2):
    ea,eb=err[a],err[b]; both=(ea&eb).sum(); union=(ea|eb).sum()
    null=np.zeros(10000); mean=0
    for ix in groups:
        # Exactly the overlap under uniform within-meeting shuffling at fixed margins.
        ka,kb=ea[ix].sum(),eb[ix].sum()
        null+=rng.hypergeometric(ka,len(ix)-ka,kb,size=len(null)) if kb else 0
        mean+=ka*kb/len(ix)
    expected=ea.sum()*eb.sum()/n
    jac,lo,hi=cluster(d,ea&eb,ea|eb)
    pairs.append(dict(a=a,b=b,n=n,errors_a=ea.sum(),errors_b=eb.sum(),both_correct=(~ea&~eb).sum(),only_a=(ea&~eb).sum(),only_b=(~ea&eb).sum(),intersection=both,union=union,jaccard=jac,low=lo,high=hi,expected=expected,observed_expected=both/expected,phi=np.corrcoef(ea,eb)[0,1],stratified_expected=mean,permutation_p=(1+(np.abs(null-mean)>=abs(both-mean)-1e-9).sum())/(len(null)+1)))
for a,b in permutations(MODELS,2):
    good=err[a]&~err[b]; rate,lo,hi=cluster(d,good,err[a])
    recovery.append(dict(failing=a,rescue=b,recovered=good.sum(),errors=err[a].sum(),rate=rate,low=lo,high=hi))
for size in range(1,5):
    for models in combinations(MODELS,size):
        fail=np.logical_and.reduce([err[m] for m in models]); rate,lo,hi=cluster(d,fail,np.ones(n))
        oracle.append(dict(models='+'.join(models),errors=fail.sum(),n=n,sae=rate,low=lo,high=hi,fixed_id_time_lower_bound=100*d.loc[fail,'duration'].sum()/d.duration.sum()))
p=pd.DataFrame(pairs); idx=np.argsort(p.permutation_p.values); q=p.permutation_p.values.copy()
q[idx]=np.minimum(1,np.maximum.accumulate(p.permutation_p.values[idx]*(len(q)-np.arange(len(q)))));p['holm_p']=q
csv(p,target/'pairwise.csv'); csv(pd.DataFrame(recovery),target/'recovery.csv');csv(pd.DataFrame(oracle),target/'oracle.csv')
sub=d[d.Spatial_err&d.Acoustic_err].copy()
audit=p.set_index(['a','b'])
ref=pd.read_csv(ROOT/'evaluation/results/lsv-frontier/error_overlap.csv')
code={'L':'Qwen','Astra':'Astra','S':'Spatial','V':'Acoustic'}
for r in ref.itertuples():
    row=audit.loc[code[r.first_model],code[r.second_model]]
    assert (r.intersection,r.union)==(row.intersection,row.union)
nq=(~sub.Qwen_err&sub.Astra_err).sum();na=(sub.Qwen_err&~sub.Astra_err).sum()
any_good=(~(sub.Qwen_err&sub.Astra_err)).sum()
details={m:read_details(m) for m in MODELS}
lang=pd.read_csv(ROOT/'manifests/L/evaluation.csv').set_index(KEY)
centers=json.loads((SOURCES['Spatial']/'enrollment.json').read_text())
cases=[]
for r in sub.itertuples():
    k=(r.meeting_id,r.utterance_id);v=details['Acoustic'].loc[k];s=details['Spatial'].loc[k]
    angles=s.angular_distance;cos=v.cosine_similarity;sp=sorted(angles.values());ac=sorted(cos.values(),reverse=True)
    cases.append(dict(meeting_id=k[0],utterance_id=k[1],truth=r.speaker,text=r.text,history=json.loads(lang.loc[k,'history']),duration=r.duration,
         predictions={m:getattr(r,m) for m in MODELS},doa=s.doa_deg,directions={a:b['representative_deg'] for a,b in centers[k[0]].items()},angles=angles,cosines=cos,
         spatial_margin_deg=sp[1]-sp[0],acoustic_margin=ac[0]-ac[1],language_confidence=None,
         evidence=f'SRP nearest {r.Spatial} by {sp[1]-sp[0]:.1f} degrees; acoustic top {r.Acoustic} by {ac[0]-ac[1]:.3f} cosine. Candidate count {r.num_speakers}; correct text decisions may be guesses.'))
dump(cases,target/'sv_cases.json')
# Expected correct independent uniform guesses, conditioned on roster and the 13 cases; casewise null.
probs=1/sub.num_speakers.to_numpy();dist=np.array([1.])
for pi in probs:dist=np.convolve(dist,[1-pi,pi])
en=pd.read_csv(ROOT/'manifests/enrollment.csv')
assert en.groupby(['meeting_id','speaker']).size().eq(3).all()
baselines=[]
for mid,g in d.groupby('meeting_id'):
    roster=sorted(en.loc[en.meeting_id==mid,'speaker'].unique())
    # Prior estimated strictly from labeled registration. Ties resolved lexicographically.
    pred=roster[0]; baselines.append(dict(meeting_id=mid,n=len(g),uniform_expected_correct=(1/g.num_speakers).sum(),enrollment_majority_correct=g.speaker.eq(pred).sum(),prior_prediction=pred))
csv(pd.DataFrame(baselines),target/'chance_baselines.csv')
dump(dict(n=len(sub),qwen_only=int(nq),astra_only=int(na),both=int((~sub.Qwen_err&~sub.Astra_err).sum()),at_least_one=int(any_good),neither=int(len(sub)-any_good),expected_uniform_correct=probs.sum(),qwen_uniform_tail=dist[int((~sub.Qwen_err).sum()):].sum(),astra_uniform_tail=dist[int((~sub.Astra_err).sum()):].sum(),assumption='independent uniform guesses across utterances; descriptive null, not a causal or meeting-cluster test'),target/'sv_recovery.json')
print((target/'sv_recovery.json').read_text(),p.to_string(index=False))
dump(dict(status='COMPLETED',expected_samples=n,processed_samples=n,failed_samples=0,verification_status='Six intersections matched published counts; 13 individual cases, all directional recoveries and oracle subsets',blocker='',next_action='Include clustered uncertainty and chance comparison in final report'),target/'main_status.json')
