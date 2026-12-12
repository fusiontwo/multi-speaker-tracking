"""Separate independent source turns, independent source times and literal calibration repeats."""
import json
from study import csv,np,out,pd
from language_results import predictions
dst=out(9)/'ten_speaker_probe'
if not (dst/'private_key.csv').is_file():raise SystemExit(0)
gold=pd.read_csv(dst/'private_key.csv')
parts=[]
if (dst/'audio_predictions.csv').is_file():parts.append(pd.read_csv(dst/'audio_predictions.csv'))
for checkpoint in ['30b','4b-control']:
    language=predictions(9,checkpoint)
    if len(language):
        p=language[language.condition.eq('ten_preprobe_asr')].rename(columns={'utterance_id':'id'}).copy()
        p['prediction']=p.prediction.where(p.status.eq('ok'),'')
        parts.append(p.assign(method='Qwen '+checkpoint,k=0,candidates=10))
if not parts:raise SystemExit(0)
z=pd.concat(parts,ignore_index=True).merge(gold,on='id',validate='many_to_one')
assert not z.duplicated(['method','k','id']).any() and z.candidates.eq(10).all()
rows=[]
for (method,k,kind),g in z.groupby(['method','k','kind']):
    for pop,mask in [('all',np.ones(len(g),bool)),('strict different source turn',g.strict),
                     ('same source turn but different source time',g.same_source_turn&~g.source_time_intersection),
                     ('intersects source enrollment time',g.source_time_intersection),('clean different source turn',g.strict&g.clean)]:
        h=g.loc[mask]
        if len(h):
            wrong=h.prediction.ne(h.speaker)
            rows.append(dict(method=method,k=k,kind=kind,cohort=pop,n=len(h),targets=int(h.speaker.nunique()),turns=h.turn.nunique(),
                             errors=int(wrong.sum()),sae=100*wrong.mean(),registered=10,uniform_chance_error=90,recordings=1))
csv(z,dst/'scored.csv');csv(pd.DataFrame(rows),dst/'metrics.csv')
for model in ['Qwen 30b','Qwen 4b-control']:
    h=z[(z.method.isin([model,'ECAPA']))|((z.method=='phase')&(z.k==16))]
    joint=h.pivot(index='id',columns='method',values='prediction')
    if {model,'ECAPA','phase'}<=set(joint):
        subset=joint.dropna().join(gold.set_index('id'))
        csv(subset.reset_index(),dst/('matched_'+model.replace(' ','_')+'.csv'))
