"""Evaluate only targets with both reference draws committed and match IDs across three modalities."""
import hashlib,json
from study import KEY,aligned,cluster,csv,np,out,pd
dst=out(2)/'astra_dose'
if not (dst/'blind_requests.json').exists():raise SystemExit(0)
traces=pd.read_csv(dst/'blind_sv_and_refs.csv')
gold=aligned()[KEY+['speaker','Spatial','Acoustic','split']];rows=[]
for j in json.loads((dst/'blind_requests.json').read_text()):
    path=dst/'responses'/(j['condition']+'_'+j['meeting_id']+'_'+j['utterance_id']+'.json')
    if not path.is_file():continue
    r=json.loads(path.read_text());assert r['content_sha256']==j['hash']==hashlib.sha256(j['content'].encode()).hexdigest()
    rows.append(dict(meeting_id=r['meeting_id'],utterance_id=r['utterance_id'],count=1,seed=int(j['condition'].split('seed')[-1]),
                     prompt_hash=j['hash'],language=r['predicted_speaker'],valid=r['inference_status']=='ok'))
for f in (out(3)/'astra_context').glob('*_base10.json'):
    r=json.loads(f.read_text())
    for seed in [7,19]:
        rows.append(dict(meeting_id=r['meeting_id'],utterance_id=r['utterance_id'],count=3,seed=seed,prompt_hash=r['content_sha256'],
                         language=r['predicted_speaker'],valid=r['inference_status']=='ok'))
z=traces.merge(pd.DataFrame(rows),on=KEY+['count','seed','prompt_hash'],how='left',validate='one_to_one').merge(gold,on=KEY,validate='many_to_one')
z['returned']=z.valid.notna()
control=z[z['count'].eq(3)]
assert len(control)==94 and control.spatial.eq(control.Spatial).all() and control.acoustic.eq(control.Acoustic).all()
csv(z,dst/'scored_doses.csv')
coverage=z[z['count'].eq(1)].groupby('split').agg(required=('returned','size'),returned=('returned','sum')).reset_index()
csv(coverage,dst/'coverage.csv');result=[]
for split,group in [('all',z),*list(z.groupby('split'))]:
    complete=group.groupby(KEY).returned.sum().eq(4)
    h=group[pd.MultiIndex.from_frame(group[KEY]).isin(complete[complete].index)].copy()
    if not len(h):continue
    for name in ['language','spatial','acoustic']:
        h['error']=h[name].ne(h.speaker)
        if name=='language':h['error']|=h.valid.ne(True)
        pairs=h.pivot(index=KEY+['seed'],columns='count',values='error').astype(float)
        pairs['gain']=pairs[1]-pairs[3]
        per=pairs.groupby(KEY).mean().reset_index()
        point,lo,hi=cluster(per,per.gain,np.ones(len(per)))
        result.append(dict(split=split,model='Astra' if name=='language' else name.title(),targets=len(per),meetings=per.meeting_id.nunique(),
                           seed_pairs=len(pairs),baseline_sae=100*per[1].mean(),three_sae=100*per[3].mean(),gain_pp=point,
                           low=lo if len(per)>1 else np.nan,high=hi if len(per)>1 else np.nan,
                           recovered_seed_decisions=int((pairs.gain>0).sum()),introduced_seed_decisions=int((pairs.gain<0).sum())))
csv(pd.DataFrame(result,columns=['split','model','targets','meetings','seed_pairs','baseline_sae','three_sae','gain_pp','low','high',
                                 'recovered_seed_decisions','introduced_seed_decisions']),dst/'metrics.csv')
