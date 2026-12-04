"""Retain every small-language implementation in a sensitivity analysis of the same residual errors."""
from itertools import combinations
from study import KEY,ROOT,aligned,cluster,csv,np,out,pd,SEED
base=aligned()
q=pd.read_csv(ROOT/'llm-only/comparison-30b/results/4b-control/predictions.csv',keep_default_na=False)
z=base.merge(q[KEY+['predicted_speaker','inference_status']].rename(columns={'predicted_speaker':'Qwen4Q','inference_status':'Qwen4Q_status'}),on=KEY,validate='one_to_one')
assert len(z)==902
z['Qwen4Q_ok']=z.Qwen4Q_status.eq('ok')
we=pd.read_csv(out(6)/'encoder_predictions.csv')[KEY+['WeSpeaker_err']]
z=z.merge(we,on=KEY,validate='one_to_one')
methods=['Qwen4B','Qwen4Q','Qwen','Astra']
zs=[];support=[];paired=[]
for study,t in [('A',z),('official B',z[z.split.eq('eval_set')])]:
    cal=t[t.Spatial_err&t.Acoustic_err]
    for group,g in [('Spatial and Acoustic',cal),('Spatial and both voice encoders',cal[cal.WeSpeaker_err])]:
        # Preserve all four predictions from the same draw when constructing the
        # chance control. No language model is selected from the test outcomes.
        correct=np.array([(g[m].eq(g.speaker)&g[m+'_ok']).to_numpy() for m in methods]).T
        names=methods+['any of the four']
        counts=np.append(correct.sum(axis=0),correct.any(axis=1).sum())
        null=np.zeros((10000,5),int);rng=np.random.default_rng(SEED)
        for mid,part in g.groupby('meeting_id'):
            universe=t[t.meeting_id.eq(mid)]
            labels=universe[methods].astype(str).to_numpy(dtype='U16')
            for k,m in enumerate(methods):
                labels[~universe[m+'_ok'].to_numpy(),k]=''
            targets=part.speaker.to_numpy(dtype='U16')
            picks=np.argsort(rng.random((len(null),len(universe))),axis=1)[:,:len(part)]
            ok=labels[picks]==targets[None,:,None]
            null[:,:4]+=ok.sum(1)
            null[:,-1]+=ok.any(2).sum(1)
        for k,m in enumerate(names):
            draw=null[:,k];number=int(counts[k])
            support.append(dict(protocol=study,prior_misses=group,language=m,n=len(g),meetings=g.meeting_id.nunique(),correct=number,
                                expected=draw.mean(),null_low=np.quantile(draw,.025),null_high=np.quantile(draw,.975),
                                p_one_sided=(np.count_nonzero(draw>=number)+1)/(len(draw)+1)))
        for i,j in combinations(range(4),2):
            a,b=correct[:,i],correct[:,j]
            paired.append(dict(protocol=study,prior_misses=group,a=methods[i],b=methods[j],n=len(a),a_only=int((a&~b).sum()),b_only=int((~a&b).sum()),both=int((a&b).sum()),neither=int((~a&~b).sum())))
        if study=='A' and group=='Spatial and Acoustic':
            zs=g[KEY+['speaker','split','WeSpeaker_err']+methods].copy()
csv(zs,out(7)/'joint_cases_language_implementations.csv')
csv(pd.DataFrame(support),out(7)/'joint_language_implementation_nulls.csv')
csv(pd.DataFrame(paired),out(7)/'joint_language_implementation_pairs.csv')
