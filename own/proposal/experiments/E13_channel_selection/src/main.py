from study import *
dst=out(13);cfg=json.loads((dst/'capture_config.json').read_text());labels=pd.read_csv(dst/'private_source_windows.csv').set_index('id')
records=[]; strata=[]
for ep in sorted((dst/'capture_predictions').iterdir()):
    for f in sorted(ep.glob('*.json')):
        r=json.loads(f.read_text());s=labels.loc[r['id']]
        for mask in r['sv']:
            records.append(dict(episode=ep.name,id=r['id'],phase=s.phase,duration=s.end-s.start,speaker=s.speaker,**{k:v for k,v in mask.items() if k!='mask'},mask=' '.join(map(str,mask['mask']))))
        for method,pred in r['voice'].items():
            records.append(dict(episode=ep.name,id=r['id'],phase=s.phase,duration=s.end-s.start,speaker=s.speaker,k=1 if method=='central_ch1' else 16,strategy=method,prediction=pred,margin=np.nan,accessed_channels=1 if method=='central_ch1' else 16,mask='1' if method=='central_ch1' else 'all'))
d=pd.DataFrame(records);csv(d,dst/'predictions.csv');d['error']=d.prediction.ne(d.speaker)
test=d[d.phase.eq('test')].copy()
assert len(test)==len(test.drop_duplicates(['episode','id','k','strategy']))
ref=test[(test.k==4)&(test.strategy=='distributed')][['episode','id','error']].rename(columns={'error':'base'})
test=test.merge(ref,on=['episode','id'],validate='many_to_one')
rows=[];per_ep=[]
for (k,strategy),g in test.groupby(['k','strategy']):
    total=len(g);err=g.error;baseline=g.base
    vec=g.assign(recovered=baseline&~err,introduced=~baseline&err).groupby('id')[['error','base','recovered','introduced']].mean()
    w=draws(vec.index,2500);ci=bounds(100*(w@vec.error.values)/len(vec))
    rows.append(dict(k=k,strategy=strategy,n=total,unique_windows=len(vec),replays=g.episode.nunique(),errors=err.sum(),base_errors=baseline.sum(),sae=100*err.mean(),source_window_low=ci[0],source_window_high=ci[1],recovered=(baseline&~err).sum(),unrecovered=(baseline&err).sum(),introduced=(~baseline&err).sum(),net=baseline.sum()-err.sum(),avg_accessed=g.accessed_channels.mean(),fixed_id_time=100*g.loc[err,'duration'].sum()/g.duration.sum(),short_errors=(err&(g.duration<=.75)).sum(),short_n=(g.duration<=.75).sum()))
    for ep,h in g.groupby('episode'):per_ep.append(dict(episode=ep,k=k,strategy=strategy,n=len(h),sae=100*h.error.mean()))
for k,g in test[test.strategy.isin(['central','distributed','aperture','random7','random19','random31','quality','speaker'])].groupby('k'):
    a=g.groupby(['episode','id']).agg(error=('error','min'),base=('base','first')).reset_index()
    rows.append(dict(k=k,strategy='Oracle among evaluated masks',n=len(a),unique_windows=a.id.nunique(),replays=a.episode.nunique(),errors=a.error.sum(),base_errors=a.base.sum(),sae=100*a.error.mean(),recovered=(a.base&~a.error).sum(),introduced=(~a.base&a.error).sum(),net=a.base.sum()-a.error.sum()))
csv(pd.DataFrame(rows),dst/'summary.csv');csv(pd.DataFrame(per_ep),dst/'repeatability.csv')
expected=(len(cfg['episodes'])-1)*len(labels[labels.phase.ne('calibration')])
done=len(d[['episode','id']].drop_duplicates())
dump(dict(status='COMPLETED' if expected==done else 'PARTIAL',expected_samples=expected,processed_samples=done,failed_samples=0,dataset='Physical UMA-16 calibrated nine-loudspeaker replay (one ICSI source)',verification_status='Every policy joined to identical source and rerecording keys; fixed 4-mic error set; one real recording clock per repetition',blocker='',next_action='Scope copy to physical playback and read-only processing; no population or power claims'),dst/'main_status.json')
