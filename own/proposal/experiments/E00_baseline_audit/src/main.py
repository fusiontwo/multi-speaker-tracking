import hashlib,itertools,sys
from study import *
from whisper_like import EnglishTextNormalizer
from kaldialign import edit_distance

d=aligned(); target=out(0); normal=EnglishTextNormalizer()
d['words']=d.text.map(normal)
metric=[]; mappings=[]
groups={'All':'all','Linguistic Ambiguity (proxy)':'linguistic_ambiguity_proxy','Spatial Ambiguity':'spatial_ambiguity','Short Utterances':'short_utterances'}
for m,base in SOURCES.items():
    receipt=json.loads((base/'receipt.json').read_text())
    assert hashlib.sha256((base/'predictions.csv').read_bytes()).hexdigest()==receipt['predictions_sha256']
    for mid,g in d.groupby('meeting_id'):
        fix=assignment(g,m)
        for name,flag in groups.items():
            part=g[g[flag].eq(1)].sort_values(['start_time','end_time','utterance_id'])
            if part.empty:continue
            valid=part[part[m+'_ok']]
            speakers=sorted(set(part.speaker)|set(valid[m]))
            ref=[(' '.join(part.loc[part.speaker==s,'words'])).split() for s in speakers]
            hyp=[(' '.join(valid.loc[valid[m]==s,'words'])).split() for s in speakers]
            counts=np.array([[edit_distance(a,b)['total'] for b in hyp] for a in ref])
            rr,cc=linear_sum_assignment(counts)
            time=np.array([[valid.loc[(valid.speaker==a)&(valid[m]==b),'duration'].sum() for b in speakers] for a in speakers])
            best=max(sum(time[i,j] for i,j in enumerate(p)) for p in itertools.permutations(range(len(speakers))))
            mappings.append(dict(meeting_id=mid,group=name,model=m,n=len(part),errors=part[m+'_err'].sum(),seconds=part.duration.sum(),der_seconds=part.duration.sum()-best,
                missed=part.loc[~part[m+'_ok'],'duration'].sum(),fixed_map_seconds=part.loc[part[m].map(fix).ne(part.speaker)|~part[m+'_ok'],'duration'].sum(),
                id_error_seconds=part.loc[part[m+'_err'],'duration'].sum(),edits=counts[rr,cc].sum(),words=sum(map(len,ref))))
by=pd.DataFrame(mappings);csv(by,target/'per_meeting.csv')
tot=by.groupby(['group','model'],sort=False).sum(numeric_only=True).reset_index()
for name,a,b in [('SAE','errors','n'),('DER','der_seconds','seconds'),('cpWER','edits','words'),('fixed_map_DER','fixed_map_seconds','seconds'),('fixed_ID_time','id_error_seconds','seconds')]:tot[name]=100*tot[a]/tot[b]
csv(tot,target/'independent_metrics.csv')
ref=pd.read_csv(ROOT/'evaluation/results/lsv-frontier/oracle_metrics.csv')
labels=dict(L='Qwen',Astra='Astra',S='Spatial',V='Acoustic')
for row in ref.itertuples():
    test=tot[(tot.model==labels[row.model])&(tot.group==row.group)].iloc[0]
    assert np.isclose(row.rate,100*test.missed/test.seconds if row.metric=='Miss' else test[row.metric])
base=pd.read_csv(ROOT/'evaluation/results/lsv-frontier/metrics.csv')
for row in base.itertuples():
    v=tot[(tot.model==labels[row.model])&(tot.group==row.group)].iloc[0]
    assert (row.n,row.errors)==(v.n,v.errors)
for modality in 'LSV':
    x=pd.read_csv(ROOT/'manifests'/modality/'evaluation.csv')
    assert 'speaker' not in x and 'source_speaker' not in x
    assert list(x[KEY].itertuples(index=False,name=None))==list(d[KEY].itertuples(index=False,name=None))
en=pd.read_csv(ROOT/'manifests/enrollment.csv')
assert not set(map(tuple,en[KEY].values)) & set(map(tuple,d[KEY].values))
assert (d.groupby('meeting_id').start_time.min()>=en.groupby('meeting_id').end_time.max()).all()
print(tot[tot.group=='All'].to_string(index=False))
dump(dict(status='COMPLETED',expected_samples=902,processed_samples=len(d),failed_samples=0,verification_status='Independent SAE, duration permutations and minimum-edit cpWER match all published cells',blocker='',next_action='Review protocol report and full-run integrity check'),target/'main_status.json')
