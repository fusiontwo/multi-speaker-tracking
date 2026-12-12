"""Score clean, closed-roster, novel-speaker, and same-source-turn conditions separately."""
from study import KEY, csv, out, pd, np
from language_results import predictions
dst=out(8)/'earnings16'
if not (dst/'protocol.json').exists():raise SystemExit(0)
gold=pd.read_csv(dst/'scoring_key_private.csv')
rows=[]
audio=dst/'audio_predictions.csv'
if audio.exists():
    rows.append(pd.read_csv(audio))
models=[]
for checkpoint,label in [('30b','Qwen'),('4b-control','Qwen4Q')]:
    language=predictions(8,checkpoint)
    lang=language[language.condition.eq('earnings_one_turn')].rename(columns={'utterance_id':'id'})
    if len(lang):
        lang=lang.assign(panel='whole_turn_one_prior_turn',method=label,k=0,accessed=0,
                         prediction=lang.prediction.where(lang.status.eq('ok'),''))
        rows.append(lang[['panel','id','method','k','accessed','prediction']])
        models.append(label)
if not rows:raise SystemExit(0)
p=pd.concat(rows,ignore_index=True).merge(gold,on=['panel','id'],validate='many_to_one')
assert not p.duplicated(['panel','id','method','k']).any()
csv(p,dst/'scored.csv');summary=[]
for (panel,method,k),g in p.groupby(['panel','method','k']):
    for population,flag in [('all including first appearances',np.ones(len(g),bool)),('already enrolled',g.in_roster),
                            ('previously unknown identities',~g.in_roster),('all 10 enrolled',g.registered.eq(10)),
                            ('known and different source turn',g.in_roster&~g.same_turn_reference),
                            ('known and shares source turn',g.in_roster&g.same_turn_reference),('known and clean target',g.in_roster&g.clean)]:
        t=g[flag]
        if len(t):
            wrong=t.prediction.ne(t.source_identity)
            summary.append(dict(panel=panel,method=method,k=k,cohort=population,n=len(t),source_turns=t.turn_id.nunique(),
                                target_voices=t.source_identity.nunique(),registered_min=t.registered.min(),registered_max=t.registered.max(),
                                errors=wrong.sum(),sae=100*wrong.mean(),complete_profile_coverage=100*t.in_roster.mean(),
                                chance_error=100*np.mean(1-t.in_roster.astype(float)/t.registered),independent_recordings=1))
csv(pd.DataFrame(summary),dst/'metrics.csv')
if audio.exists():
    comparisons=[]
    physical=p[p.method.str.startswith('phase')&p.in_roster]
    for panel,g in physical.groupby('panel'):
        base=g[g.method.eq('phase channel index spread')&g.k.eq(4)].set_index('id').prediction
        for (method,k),t in g.groupby(['method','k']):
            earlier=t.id.map(base).ne(t.source_identity);after=t.prediction.ne(t.source_identity)
            comparisons.append(dict(panel=panel,method=method,k=k,baseline='4 channel index spread',n=len(t),
                                    baseline_errors=earlier.sum(),errors=after.sum(),recovered=(earlier&~after).sum(),
                                    introduced=(~earlier&after).sum(),net_pp=100*(earlier.mean()-after.mean())))
    csv(pd.DataFrame(comparisons),dst/'channel_recovery.csv')
for label in models if audio.exists() else []:
    chosen=p[p.method.isin(['ECAPA',label])|((p.method=='phase channel index spread')&(p.k==16))]
    pivot=chosen.pivot(index=['panel','id'],columns='method',values='prediction').dropna()
    common=pivot.join(gold.set_index(['panel','id']))
    name='matched_physical_LSV.csv' if label=='Qwen' else 'matched_physical_LSV_4b.csv'
    csv(common.reset_index(),dst/name)
