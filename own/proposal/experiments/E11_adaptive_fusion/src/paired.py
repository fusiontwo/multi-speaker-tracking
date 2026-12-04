"""Quantify the incremental value of language on exactly the same S/V decisions."""
from study import *
d=aligned().query("split=='eval_set'").set_index(KEY)
p=pd.read_csv(out(11)/'policy_predictions.csv').pivot(index=KEY,columns='policy',values='prediction')
rows=[]
def compare(g,base,proposed,reference,label):
    b=g[base].ne(g.speaker);h=g[proposed].ne(g.speaker)
    delta,lo,hi=cluster(g.reset_index(),b.astype(int)-h.astype(int),np.ones(len(b)))
    rows.append(dict(reference=reference,policy=label,n=len(g),meetings=g.reset_index().meeting_id.nunique(),errors=h.sum(),reference_errors=b.sum(),
                     recovered=(b&~h).sum(),new_errors=(~b&h).sum(),net_pp=delta,low=lo,high=hi))
p=p.join(d.speaker)
for base,name in [('SV uniform','SV + Astra uniform'),('SV uniform','SV + Qwen uniform'),('SV fixed','SV + Astra tuned'),
                  ('SV fixed','SV selective Astra'),('SV uniform','SV adaptive weight')]:
    compare(p,base,name,base,name)
new=pd.read_csv(out(3)/'predictions.csv')
panel=new[(new.model=='Qwen')&(new.condition=='sv_top2')&(new.split=='eval_set')].set_index(KEY)
if len(panel):
    h=p.join(panel.prediction.rename('refined'),how='inner')
    compare(h,'SV fixed','refined','SV fixed, matched evaluated top-two panel','Qwen with S/V top two')
csv(pd.DataFrame(rows),out(11)/'incremental_language.csv')
