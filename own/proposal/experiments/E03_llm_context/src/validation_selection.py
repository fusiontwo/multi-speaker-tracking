"""Do not choose a prompt until the entire separately declared development panel is complete."""
from study import *
dst=out(3);d=aligned();z=pd.read_csv(dst/'predictions.csv',keep_default_na=False)
order=['base10','ctx0','ctx3','ctx20','ctx30','full','description','topics','constrained']
# Three keys per dev meeting selected by the same label-free ordering as the inference schedule.
panel=set()
for mid,g in d[d.split=='dev_set'].groupby('meeting_id'):
    import hashlib
    ids=sorted(g.utterance_id,key=lambda u:hashlib.sha256(('20261203'+mid+u).encode()).digest())[:3]
    panel|={(mid,u) for u in ids}
rows=[]
for model in ['Qwen','Qwen4Q']:
    g=z[z.model.eq(model)&z.condition.isin(order)].copy();g['error']=g.prediction.ne(g.speaker)|g.status.ne('ok')
    p=g.pivot(index=KEY,columns='condition',values='error').reindex(columns=order)
    dev=p.reindex(pd.MultiIndex.from_tuples(sorted(panel),names=KEY))
    row=dict(model=model,declared_development_keys=len(panel),dev_complete_keys=dev.notna().all(axis=1).sum(),selected='',status='waiting for complete frozen development panel')
    if dev.notna().all().all():
        choice=min(order,key=lambda c:dev[c].mean())
        evalkeys=pd.MultiIndex.from_frame(d.loc[d.split=='eval_set',KEY]);test=p.reindex(evalkeys).dropna(subset=['base10',choice])
        delta=test.base10.astype(float)-test[choice].astype(float)
        effect,lo,hi=cluster(test.reset_index(),delta,np.ones(len(test))) if len(test) else (np.nan,np.nan,np.nan)
        row.update(selected=choice,status='selected using only predeclared complete development targets',dev_sae=100*dev[choice].mean(),eval_n=len(test),base_sae=100*test.base10.mean(),selected_sae=100*test[choice].mean(),net_pp=effect,net_low=lo,net_high=hi)
    rows.append(row)
csv(pd.DataFrame(rows),dst/'validation_selected_prompts.csv')
