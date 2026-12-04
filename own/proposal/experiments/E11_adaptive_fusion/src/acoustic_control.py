"""Compare cross-modal fusion with two distinct encoders on the identical microphone waveform."""
from itertools import combinations
from collections import Counter
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from study import *

dst=out(11)
original=aligned()
candidates={(r['meeting_id'],r['utterance_id']):r for r in json.loads((out(10)/'candidate_scores.json').read_text())}
we={}
for path in (out(6)/'wespeaker').glob('MTG_*.json'):
    file=json.loads(path.read_text())
    for row in file['records']:
        we[file['meeting_id'],row['utterance_id']]=row
assert set(we)==set(map(tuple,original[KEY].to_numpy()))
cfg=json.loads((dst/'policy_config.json').read_text())
dev=original[original.split.eq('dev_set')]
eval_set=original[original.split.eq('eval_set')]
assert set(dev.meeting_id)==set(cfg['dev_meetings']) and set(eval_set.meeting_id)==set(cfg['eval_meetings'])
def nll(logtemp):
    losses=[]
    for row in dev.itertuples():
        scores=we[row.meeting_id,row.utterance_id]['scores']
        roster=sorted(scores)
        probs=softmax(np.array([scores[s] for s in roster])/np.exp(logtemp))
        losses.append(-np.log(max(1e-12,probs[roster.index(row.speaker)])))
    return np.mean(losses)
temperature=np.exp(minimize_scalar(nll,bounds=(-6,6),method='bounded').x)
predictions=[];fields=['ECAPA','WeSpeaker','Spatial']
for row in original.itertuples():
    key=(row.meeting_id,row.utterance_id)
    r,w=candidates[key],we[key];roster=sorted(r['voice_scores'])
    assert not w['error'] and set(w['scores'])==set(roster)==set(r['spatial_scores'])
    probabilities=[softmax(np.array([r['voice_scores'][s] for s in roster])/cfg['voice_temp']),
                   softmax(np.array([w['scores'][s] for s in roster])/temperature),
                   softmax(-np.array([r['spatial_scores'][s] for s in roster])/cfg['spatial_temp'])]
    pred=dict(meeting_id=row.meeting_id,utterance_id=row.utterance_id,split=row.split,speaker=row.speaker,
              duration=row.duration,Qwen=row.Qwen,Astra=row.Astra)
    for k in (1,2,3):
        for choice in combinations(range(3),k):
            pred['+'.join(fields[i] for i in choice)]=roster[np.argmax(np.mean([probabilities[i] for i in choice],axis=0))]
    assert pred['ECAPA']==row.Acoustic and pred['Spatial']==row.Spatial and pred['WeSpeaker']==w['prediction']
    predictions.append(pred)
z=pd.DataFrame(predictions)
test=z[z.split.eq('eval_set')].copy()
official=pd.read_csv(dst/'policy_predictions.csv').query("policy=='SV uniform'").set_index(KEY)
assert test.set_index(KEY)['ECAPA+Spatial'].sort_index().equals(official.prediction.sort_index())
csv(z,dst/'acoustic_control_predictions.csv')
rows=[]
for name,t in [('official',test),('short',test[test.duration.le(.75)]),('longer',test[test.duration.gt(.75)])]:
    for baseline,policy in [('ECAPA','WeSpeaker'),('ECAPA','ECAPA+WeSpeaker'),('ECAPA','ECAPA+Spatial'),
                            ('ECAPA+WeSpeaker','ECAPA+Spatial'),('ECAPA+WeSpeaker','ECAPA+WeSpeaker+Spatial'),
                            ('ECAPA+Spatial','ECAPA+WeSpeaker+Spatial'),('WeSpeaker','WeSpeaker+Spatial')]:
        before=t[baseline].ne(t.speaker);after=t[policy].ne(t.speaker)
        gain,lo,hi=cluster(t,before.astype(int)-after.astype(int),np.ones(len(t)))
        net=(before.astype(int)-after.astype(int)).groupby(t.meeting_id).sum()
        weights=Counter({0:1})
        for difference in net[net.ne(0)].astype(int):
            pairs=Counter()
            for total,count in weights.items():
                pairs[total+difference]+=count;pairs[total-difference]+=count
            weights=pairs
        tail=sum(v for k,v in weights.items() if abs(k)>=abs(net.sum()))/sum(weights.values())
        rows.append(dict(group=name,baseline=baseline,policy=policy,n=len(t),meetings=t.meeting_id.nunique(),
                         baseline_errors=before.sum(),errors=after.sum(),recovered=(before&~after).sum(),introduced=(~before&after).sum(),
                         net_pp=gain,low=lo,high=hi,paired_meeting_sign_p=tail))
effects=pd.DataFrame(rows)
for _,group in effects.groupby('group'):
    ordered=group.sort_values('paired_meeting_sign_p')
    adjusted=np.maximum.accumulate(ordered.paired_meeting_sign_p.to_numpy()*np.arange(len(ordered),0,-1))
    effects.loc[ordered.index,'holm_seven_contrasts']=np.minimum(adjusted,1)
csv(effects,dst/'acoustic_control_contrasts.csv')
joint=[];pairwise=[]
for label,t in [('A',z),('B',test)]:
    for a,b in combinations(['Qwen','Astra','Spatial','ECAPA','WeSpeaker'],2):
        e=t[a].ne(t.speaker);f=t[b].ne(t.speaker)
        rate,low,high=cluster(t,e&f,e|f)
        joint_expected=e.sum()*f.sum()/len(t)
        pairwise.append(dict(population=label,a=a,b=b,n=len(t),a_errors=e.sum(),b_errors=f.sum(),both=(e&f).sum(),
                             union=(e|f).sum(),jaccard=rate,low=low,high=high,expected_under_independence=joint_expected))
    for names in [('ECAPA','Spatial'),('ECAPA','WeSpeaker'),('ECAPA','Spatial','WeSpeaker')]:
        q=t[t[list(names)].ne(t.speaker,axis='index').all(axis=1)]
        joint.append(dict(population=label,models='+'.join(names),n=len(t),joint_errors=len(q),
                          qwen_only=((q.Qwen==q.speaker)&(q.Astra!=q.speaker)).sum(),astra_only=((q.Qwen!=q.speaker)&(q.Astra==q.speaker)).sum(),
                          both_language=((q.Qwen==q.speaker)&(q.Astra==q.speaker)).sum(),neither_language=((q.Qwen!=q.speaker)&(q.Astra!=q.speaker)).sum(),
                          spatial_correct=q.Spatial.eq(q.speaker).sum(),wespeaker_correct=q.WeSpeaker.eq(q.speaker).sum()))
csv(pd.DataFrame(joint),out(7)/'two_acoustic_encoder_joint_errors.csv')
csv(pd.DataFrame(pairwise),out(7)/'two_acoustic_encoder_pairs.csv')
dump(dict(WeSpeaker_temperature=temperature,spatial_temperature=cfg['spatial_temp'],ECAPA_temperature=cfg['voice_temp'],
          validation_meetings=cfg['dev_meetings'],test_meetings=cfg['eval_meetings'],weights='uniform over the chosen models; no fitting on test; all models receive identical references',
          interpretation='two single-channel speaker encoders versus one plus array processing; equal number of model outputs, compute budgets not matched'),
     dst/'acoustic_control_config.json')
