from itertools import combinations
from study import *
from common.evaluation.language_results import predictions
from oracle_metrics import score_meeting
from whisper_like import EnglishTextNormalizer
dst=out(8);metrics=[];overlap=[];strata=[]
for study,folder,label in [(8,dst,'cross'),(1,out(1)/'protocol_C','C')]:
    if study==8:d=pd.read_csv(folder/'private_reference.csv');d=d[d.phase.eq('evaluation')].copy()
    else:d=pd.read_csv(folder/'evaluation_private.csv');d['dataset']='NOTSOFAR-C'
    audio=[];centers={}
    for f in sorted((folder/'audio_predictions').glob('*.json')):
        val=json.loads(f.read_text());audio.extend(val['predictions']);centers[f.stem]=val['enrollment_angles']
    if not audio:continue
    aud=pd.DataFrame(audio);rows=d.merge(aud,on=KEY,validate='one_to_one');rows['sp_available']=rows.meeting_id.map(lambda m:bool(centers[m]))
    ll=predictions(study);ll['prediction']=ll.prediction.fillna('');rows=rows.merge(ll[KEY+['prediction','status']].rename(columns={'prediction':'Qwen','status':'Qwen_status'}),on=KEY,how='left',validate='one_to_one')
    rows['words']=rows.text.map(EnglishTextNormalizer())
    rows['target_gap']=rows.apply(lambda r:min((abs((centers[r.meeting_id][r.speaker]-v+180)%360-180) for s,v in centers[r.meeting_id].items() if s!=r.speaker),default=np.nan) if r.sp_available else np.nan,axis=1)
    csv(rows.drop(columns=[k for k in ['angles','cosines'] if k in rows]),dst/('scored_'+label+'.csv'))
    for dataset,g in rows.groupby('dataset'):
        cohorts={'available':g,'matched_LSV':g[g.sp_available&g.Qwen_status.notna()],'matched_LV':g[g.Qwen_status.notna()]}
        for cohort,frame in cohorts.items():
            for model in ['Qwen','Spatial','Acoustic']:
                t=frame if model=='Acoustic' else (frame[frame.sp_available] if model=='Spatial' else frame[frame.Qwen_status.notna()])
                if t.empty:continue
                ok=t.status.eq('ok') if model!='Qwen' else t.Qwen_status.eq('ok')
                t=t.assign(H=t[model].fillna(''),H_ok=ok,H_inference_status=np.where(ok,'ok','error'),H_predicted_speaker=t[model].fillna(''))
                for condition,group in [('All',t),('Short',t[t.duration<=.75]),('Non-short',t[t.duration>.75]),('Close',t[t.target_gap<=15]),('Distinct',t[t.target_gap>15])]:
                    if group.empty:continue
                    er=~group.H_ok|group.H.ne(group.speaker);rate,lo,hi=cluster(group,er,np.ones(len(group)))
                    stat=[score_meeting(x,'H') for _,x in group.groupby('meeting_id')]
                    panel=g[g.meeting_id.isin(group.meeting_id)]
                    if model=='Spatial':panel=panel[panel.sp_available]
                    all_targets=len(group)==len(panel)
                    seconds=group.duration.sum()
                    conditional_der=100*sum(x['der_seconds'] for x in stat)/seconds
                    words=sum(x['reference_words'] for x in stat)
                    conditional_cpwer=100*sum(x['edits'] for x in stat)/words if words else np.nan
                    meetings=group.meeting_id.nunique()
                    metrics.append(dict(dataset=dataset,cohort=cohort,model=model,condition=condition,n=len(group),meetings=meetings,
                                        invalid=(~group.H_ok).sum(),errors=er.sum(),sae=rate,
                                        low=lo if meetings>1 else np.nan,high=hi if meetings>1 else np.nan,
                                        der=conditional_der if all_targets else np.nan,cpwer=conditional_cpwer if all_targets else np.nan,
                                        complete_sampled_meetings=all_targets,fixed_id_time_error=100*group.loc[er,'duration'].sum()/seconds,
                                        subset_refit_der=conditional_der,subset_refit_reassigned_reference_cpwer=conditional_cpwer))
                for bounds_ in [(2,2),(3,4),(5,6),(7,8),(9,10),(11,100)]:
                    z=t[t.num_speakers.between(*bounds_)]
                    if len(z) and cohort=='available':
                        err=(~z.H_ok)|z.H.ne(z.speaker);rate,lo,hi=cluster(z,err,np.ones(len(z)));strata.append(dict(dataset=dataset,model=model,roster=f'{bounds_[0]}–{bounds_[1]}',n=len(z),meetings=z.meeting_id.nunique(),sae=rate,low=lo,high=hi,chance_error=100*(1-1/z.num_speakers).mean()))
        for a,b in combinations(['Qwen','Spatial','Acoustic'],2):
            g0=g
            if 'Spatial' in [a,b]:g0=g0[g0.sp_available]
            if 'Qwen' in [a,b]:g0=g0[g0.Qwen_status.notna()]
            if g0.empty:continue
            ea=g0[a]!=g0.speaker;eb=g0[b]!=g0.speaker
            overlap.append(dict(dataset=dataset,a=a,b=b,n=len(ea),meetings=g0.meeting_id.nunique(),intersection=(ea&eb).sum(),union=(ea|eb).sum(),jaccard=100*(ea&eb).sum()/(ea|eb).sum() if (ea|eb).any() else np.nan))
csv(pd.DataFrame(metrics),dst/'metrics.csv');csv(pd.DataFrame(overlap),dst/'overlap.csv');csv(pd.DataFrame(strata),out(9)/'cross_dataset_strata.csv')
dump(dict(status='PARTIAL',expected_samples=len(json.loads((dst/'language_requests.json').read_text())),processed_samples=len(pd.read_csv(dst/'scored_cross.csv')),failed_samples=int(pd.read_csv(dst/'scored_cross.csv').status.ne('ok').sum()),dataset='AMI / ICSI; NOTSOFAR-C separate',verification_status='Speech score and invalid cases retained, full-array/partial-modality denominators separated',blocker='Complete array audio and utterance transcripts not jointly established for WOLF; ICSI spatial geometry not verified',next_action='Finish matching local language calls before generalization claims'),dst/'main_status.json')
