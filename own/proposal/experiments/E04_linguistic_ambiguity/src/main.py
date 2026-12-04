from itertools import product
from scipy.stats import spearmanr,rankdata
from study import *
from common.statistics.conditions import summarize
import re
dst=out(4); d=aligned(); scores=[]; stability=[]
for r in d.itertuples():
    values=[]; tops=[]; feas=[]
    for encoder in ['minilm','mpnet']:
        raw=json.loads(getattr(r,encoder+'_cosines')); speakers=sorted(raw); k=len(speakers)
        mat=np.array([raw[s] for s in speakers])
        pair=(mat.sum(axis=1,keepdims=True)-mat)/2
        combos=np.array(list(product(range(3),repeat=k)))
        vals=pair[np.arange(k),combos];top=vals.argmax(axis=1);tops.append(top)
        winners=vals==vals.max(axis=1,keepdims=True)
        probs=(winners/winners.sum(axis=1,keepdims=True)).mean(axis=0)
        feasible={s for s,hit in zip(speakers,winners.any(0)) if hit};feas.append(feasible)
        assert feasible==set(getattr(r,encoder+'_candidates').split(','))
        p=np.sort(probs)[::-1];nonzero=p[p>0]
        ranks=rankdata(-vals,axis=1,method='average')
        values.append(dict(top_ratio=p[0],selection_margin=p[0]-p[1],entropy=-np.dot(nonzero,np.log(nonzero))/np.log(k),candidate_count=len(nonzero),rank_variance=ranks.var(axis=0).mean(),combinations=len(top)))
        rng=np.random.default_rng(int(keyhash(r.meeting_id,r.utterance_id,encoder)[:16],16))
        for budget in [27,81,243]:
            sample=winners[rng.integers(0,len(winners),budget)]
            pv=(sample/sample.sum(1,keepdims=True)).mean(0)
            active=pv[pv>0];ent=-np.dot(active,np.log(active))/np.log(k)
            stability.append(dict(meeting_id=r.meeting_id,utterance_id=r.utterance_id,encoder=encoder,budget=budget,k=k,abs_entropy_difference=abs(ent-values[-1]['entropy'])))
    shared=feas[0]&feas[1];assert (len(shared)>=2)==bool(r.linguistic_ambiguity_proxy)
    scores.append(dict(meeting_id=r.meeting_id,utterance_id=r.utterance_id,**{k:np.mean([v[k] for v in values]) for k in values[0]},agreement=(tops[0]==tops[1]).mean(),shared_count=len(shared),**{name+'_'+key:value for name,rec in zip(['minilm','mpnet'],values) for key,value in rec.items()}))
s=pd.DataFrame(scores);csv(s,dst/'blind_scores.csv');csv(pd.DataFrame(stability).groupby(['encoder','budget','k']).agg(mean_abs_error=('abs_entropy_difference','mean'),p95_abs_error=('abs_entropy_difference',lambda x:x.quantile(.95)),n=('k','size')).reset_index(),dst/'sampling_stability.csv')
d=d.merge(s,on=KEY,validate='one_to_one')
metrics=[]
for m in MODELS:
    for col,sign in [('entropy',1),('top_ratio',-1),('selection_margin',-1),('shared_count',1),('candidate_count',1),('agreement',-1),('rank_variance',1)]:
        x=d[col]*sign;y=d[m+'_err'].astype(int);auc,ap=rank_metrics(y,x)
        metrics.append(dict(model=m,measure=col,n=len(x),risk_direction=sign,spearman=spearmanr(x,y).statistic,auroc=auc,auprc=ap,prevalence=y.mean()))
csv(pd.DataFrame(metrics),dst/'associations.csv')
bins={f'{a:.1f}–{b:.1f}':(d.entropy>=a)&(d.entropy<(b if b<1 else 1.000001)) for a,b in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1])}
csv(summarize(d,bins),dst/'entropy_bins.csv')
hist=pd.read_csv(ROOT/'manifests/L/evaluation.csv'); en=pd.read_csv(ROOT/'manifests/enrollment.csv')
d=d.merge(hist[KEY+['history']],on=KEY)
wc=lambda t:len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*",re.sub('<[^>]*>',' ',t)))
d['words']=d.text.map(wc);d['history_words']=d.history.map(lambda s:sum(map(wc,json.loads(s))))
ref_len=en.assign(n=en.text.map(wc)).groupby(['meeting_id','speaker']).n.sum()
d['reference_words']=[ref_len.loc[mid,s] for mid,s in zip(d.meeting_id,d.speaker)]
freq=d.groupby(['meeting_id','speaker']).speaker.transform('size')/d.groupby('meeting_id').speaker.transform('size')
# Descriptive only: retrospective speaker frequency and meeting fixed effects stay in the audit, outside the decision model.
X=np.column_stack([d.entropy,np.log1p(d.duration),np.log1p(d.words),np.log1p(d.history_words),np.log1p(d.reference_words),freq,pd.get_dummies(d.meeting_id,drop_first=False).values])
rank=np.linalg.matrix_rank(X);adjust=[]
for m in MODELS:
    y=d[m+'_err'].astype(float).values;beta=np.linalg.lstsq(X,y,rcond=None)[0]
    residual=y-X@beta;bread=np.linalg.pinv(X.T@X);by=[X[ix].T@residual[ix] for ix in d.groupby('meeting_id').indices.values()]
    meat=np.asarray(by).T@np.asarray(by);G=len(by);N=len(y)
    se=np.sqrt(np.maximum(0,np.diag(bread@meat@bread)*G/(G-1)*(N-1)/(N-rank)))
    adjust.append(dict(model=m,entropy_coef_pp=100*beta[0],low=100*(beta[0]-2.013*se[0]),high=100*(beta[0]+2.013*se[0]),meetings=G,n=N,long_ambiguous=((d.words>=10)&(d.linguistic_ambiguity_proxy==1)).sum()))
csv(pd.DataFrame(adjust),dst/'adjusted_associations.csv')
# Balanced round-robin of meeting × low/mid/high entropy strata. Random presentation order.
d['level']=np.minimum((3*d.entropy).astype(int),2)
pools={key:list(g.sample(frac=1,random_state=SEED).index) for key,g in d.groupby(['meeting_id','level'])}
rng=np.random.default_rng(SEED); keys=list(pools);rng.shuffle(keys);sample=[]
while len(sample)<150:
    for key in keys:
        if pools[key]:sample.append(pools[key].pop())
        if len(sample)==150:break
rng.shuffle(sample)
blind=pd.read_csv(ROOT/'manifests/blind_review.csv').set_index(KEY);packet=[];answer=[]
for i,idx in enumerate(sample):
    rr=d.iloc[idx]; b=blind.loc[rr.meeting_id,rr.utterance_id];token=keyhash(SEED,'blind',rr.meeting_id,rr.utterance_id)[:12]
    packet.append(dict(item=token,examples=b.enrollment,previous_text=b.history,current_text=b.text,best_speaker='',plausible_ids='',unable_to_judge='',confidence_0_to_100='',rationale=''))
    answer.append(dict(item=token,meeting_id=rr.meeting_id,utterance_id=rr.utterance_id,truth=rr.speaker,entropy=rr.entropy))
csv(pd.DataFrame(packet),dst/'human_packet.csv');csv(pd.DataFrame(answer),dst/'private_scoring_key.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='Both original candidate sets exactly reproduced for every row; all combinations enumerated',blocker='PENDING_HUMAN_EVALUATION',next_action='Independent raters complete the blinded 150-item packet'),dst/'main_status.json')
