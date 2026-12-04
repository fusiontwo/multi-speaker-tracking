from study import *
dst=out(9)/'wolf_twelve'
if not (dst/'inference_ready.json').is_file():raise SystemExit(0)
data=[];summary=[]
for folder in sorted(dst.glob('wolf_*')):
    p=folder/'predictions.csv'
    if not p.is_file():continue
    d=pd.read_csv(folder/'evaluation_private.csv').merge(pd.read_csv(p),on='id',validate='one_to_one')
    d['meeting_id']=folder.name;data.append(d)
if data:
    z=pd.concat(data)
    for name,part in [('all',z),*list(z.groupby('meeting_id'))]:
        for model in ['Acoustic','phase_profile']:
            for category,g in [('all',part),('short',part[part.end-part.start<=.75]),('longer',part[part.end-part.start>.75])]:
                wrong=g[model].ne(g.speaker);duration=g.end-g.start
                summary.append(dict(game=name,model=model,category=category,n=len(g),games=g.meeting_id.nunique(),independent_player_groups=1,
                                    errors=wrong.sum(),sae=100*wrong.mean(),duration_weighted=100*duration[wrong].sum()/duration.sum() if len(g) else np.nan,
                                    uniform_chance_error=100*11/12,reference='uncorrected independent-headset label'))
csv(pd.DataFrame(summary,columns=['game','model','category','n','games','independent_player_groups','errors','sae','duration_weighted','uniform_chance_error','reference']),dst/'metrics.csv')
