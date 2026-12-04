"""Illustrate the range of selection concentrations inside the original binary group."""
from study import *
dst=out(4)
x=aligned().merge(pd.read_csv(dst/'blind_scores.csv'),on=KEY,validate='one_to_one')
rows=[]
for encoder in ['minilm','mpnet']:
    g=x[(x.num_speakers==4)&(x.shared_count>=2)].copy()
    g['max_votes']=g[encoder+'_top_ratio']*81
    g['band']=pd.cut(g.max_votes,[0,41,60,75,79,80,81.0001],include_lowest=True)
    for label,z in g.groupby('band',observed=False):
        result=dict(encoder=encoder,top_votes_range=str(label),n=len(z),meetings=z.meeting_id.nunique(),
                    exactly_80=int(np.isclose(z.max_votes,80).sum()))
        for m in ['Qwen','Astra']:
            if len(z):
                rate,lo,hi=cluster(z,z[m+'_err'],np.ones(len(z)))
                result.update({m+'_sae':rate,m+'_low':lo,m+'_high':hi})
        rows.append(result)
csv(pd.DataFrame(rows),dst/'four_speaker_vote_concentration.csv')
