from itertools import combinations
from study import *
from common.statistics.conditions import summarize
from oracle_metrics import score_meeting
from whisper_like import EnglishTextNormalizer
d=aligned()
inventory=pd.read_csv(out(1)/'meeting_inventory.csv').set_index('meeting_id')
d['recording_minutes']=d.meeting_id.map(inventory.recording_seconds)/60
en=pd.read_csv(ROOT/'manifests/enrollment.csv')
cut=d.meeting_id.map(en.groupby('meeting_id').end_time.max())
elapsed=(d.start_time-cut)/(d.recording_minutes*60-cut)
dis=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv')
last={}
for (mid,s),g in dis.groupby(['meeting_id','speaker_id']):
    ends=np.sort(g.end_time.values)
    for r in g[g.evaluation_status.eq('included')].itertuples():
        prior=ends[ends<=r.start_time]
        last[mid,r.utterance_id]=r.start_time-prior[-1] if len(prior) else np.nan
d['previous_speaker_gap']=[last[mid,u] for mid,u in d[KEY].itertuples(index=False,name=None)]
groups={}
for name,lo,hi in [('2 speakers',2,2),('3–4 speakers',3,4),('5–6 speakers',5,6),('7–8 speakers',7,8),('9–10 speakers',9,10),('11+ speakers',11,100)]:
    groups[name]=d.num_speakers.between(lo,hi)
for a,b in zip([0,5,15,30,60],[5,15,30,60,np.inf]):groups[f'{a}–{b} min']=(d.recording_minutes>a)&(d.recording_minutes<=b)
for a,b in zip([0,1/3,2/3],[1/3,2/3,1.001]):groups[f'elapsed {a:.2f}–{min(b,1):.2f}']=(elapsed>=a)&(elapsed<b)
groups['speaker absent ≥60s']=d.previous_speaker_gap>=60
tab=summarize(d,groups);d['words']=d.text.map(EnglishTextNormalizer())
other=[];pairs=[];cov=[]
for name,mask in groups.items():
    g=d[mask];cov.append(dict(stratum=name,n=len(g),meetings=g.meeting_id.nunique(),expected_random_error_pct=100*(1-1/g.num_speakers).mean(),median_target_gap=g.nearest_enrollment_gap_deg.median(),median_candidate_count=g.shared_candidates.fillna('').map(lambda s:len(s.split(',')) if s else 0).median()))
    if not len(g):continue
    for m in MODELS:
        sub=g.copy();sub[m+'_inference_status']=np.where(sub[m+'_ok'],'ok','invalid');sub[m+'_predicted_speaker']=sub[m]
        nums=[score_meeting(x,m) for _,x in sub.groupby('meeting_id')]
        cp=100*sum(x['edits'] for x in nums)/max(1,sum(x['reference_words'] for x in nums))
        other.append(dict(condition=name,model=m,cpwer=cp,macro_speaker_error=100*g.groupby(['meeting_id','speaker'])[m+'_err'].mean().mean()))
    for a,b in combinations(MODELS,2):
        ea=g[a+'_err'];eb=g[b+'_err'];rate,lo,hi=cluster(g,ea&eb,ea|eb)
        pairs.append(dict(condition=name,a=a,b=b,n=len(g),intersection=(ea&eb).sum(),union=(ea|eb).sum(),jaccard=rate,low=lo,high=hi))
csv(tab.merge(pd.DataFrame(other),on=['condition','model'],how='left'),out(9)/'notsofar_strata.csv')
csv(pd.DataFrame(cov),out(9)/'coverage.csv');csv(pd.DataFrame(pairs),out(9)/'pair_overlap.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='Actual roster counts and complete recording durations; empty bins retained',blocker='',next_action='Extend AMI/ICSI strata with separate corpus-specific estimates'),out(9)/'main_status.json')
