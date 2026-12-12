"""Compare joint errors of exactly matched voices, arrays and local language checkpoints."""
import itertools
from study import ROOT,KEY,aligned,cluster,csv,np,out,pd
from language_results import predictions

dst=out(8)
source=pd.read_csv(dst/'scored_cross.csv',keep_default_na=False)
ami=source[(source.dataset=='AMI')&source.sp_available].copy()
assert len(ami)==55 and ami.meeting_id.nunique()==2
base=aligned().query("split=='eval_set'").copy()
results=[];pairs=[];strata=[];counts=[]
for checkpoint in ['4b-control','30b']:
    old=pd.read_csv(ROOT/'llm-only/comparison-30b/results'/checkpoint/'predictions.csv',keep_default_na=False)
    lang=old[KEY+['predicted_speaker','inference_status']].rename(columns={'predicted_speaker':'Language','inference_status':'L_status'})
    official=base.merge(lang,on=KEY,validate='one_to_one');assert len(official)==616
    official['S_valid']=official.Spatial_ok;official['V_valid']=official.Acoustic_ok
    new=predictions(8,checkpoint).query("condition=='base10'")
    new=new[KEY+['prediction','status']].rename(columns={'prediction':'Language','status':'L_status'})
    external=ami.merge(new,on=KEY,how='left',validate='one_to_one')
    external['S_valid']=external.status.eq('ok');external['V_valid']=external.status.eq('ok')
    for dataset,expected in [('NOTSOFAR B',official),('AMI full array',external)]:
        committed=expected.L_status.notna()
        counts.append(dict(dataset=dataset,language_checkpoint=checkpoint,expected=len(expected),processed=int(committed.sum()),
                           invalid=int((committed&expected.L_status.ne('ok')).sum()),meetings=expected.meeting_id.nunique(),
                           complete=bool(committed.all())))
        t=expected.loc[committed].copy()
        if t.empty:continue
        errors={'Language':t.Language.ne(t.speaker)|t.L_status.ne('ok'),
                'Spatial':t.Spatial.ne(t.speaker)|~t.S_valid,
                'Acoustic':t.Acoustic.ne(t.speaker)|~t.V_valid}
        for unit,g in [('pooled',t),*list(t.groupby('meeting_id'))] if dataset=='AMI full array' else [('pooled',t)]:
            idx=g.index;n=len(idx);nmeet=g.meeting_id.nunique()
            context=dict(dataset=dataset,language_checkpoint=checkpoint,scope=unit,n=n,meetings=nmeet,
                         panel_complete=bool(committed.all()))
            for name,y in errors.items():
                er=y.loc[idx];point,lo,hi=cluster(g,er,np.ones(n))
                results.append(dict(**context,method=name,errors=int(er.sum()),sae=point,
                                    low=lo if nmeet>1 else np.nan,high=hi if nmeet>1 else np.nan))
            for a,b in itertools.combinations(errors,2):
                ea,eb=errors[a].loc[idx],errors[b].loc[idx]
                union=int((ea|eb).sum());inter=int((ea&eb).sum())
                pairs.append(dict(**context,a=a,b=b,errors_a=int(ea.sum()),errors_b=int(eb.sum()),both_wrong=inter,
                                  union=union,expected_independent=ea.sum()*eb.sum()/n,
                                  jaccard=100*inter/union if union else np.nan,
                                  recover_a_with_b=int((ea&~eb).sum()),recover_b_with_a=int((~ea&eb).sum())))
            sv=errors['Spatial'].loc[idx]&errors['Acoustic'].loc[idx]
            miss=errors['Language'].loc[idx]&sv
            strata.append(dict(**context,sv_joint=int(sv.sum()),language_correct_on_sv_joint=int((sv&~miss).sum()),
                               all_three_wrong=int(miss.sum()),selection_oracle_sae=100*miss.mean(),
                               uniform_chance_sae=100*(1-1/g.num_speakers).mean()))
for file,rows in [('array_panel_coverage',counts),('array_panel_single',results),('array_panel_overlap',pairs),('array_panel_oracle',strata)]:
    csv(pd.DataFrame(rows),dst/(file+'.csv'))
if all(r['complete'] for r in counts):
    joint=ami[KEY+['speaker','Spatial','Acoustic']].copy()
    for model in ['4b-control','30b']:
        p=predictions(8,model).query("condition=='base10'")
        joint=joint.merge(p[KEY+['prediction','status']].rename(columns={'prediction':model,'status':model+'_status'}),on=KEY,validate='one_to_one')
    rows=[]
    for kind,g in [('all full-array targets',joint),('both S/V wrong',joint[joint.Spatial.ne(joint.speaker)&joint.Acoustic.ne(joint.speaker)])]:
        q=g['4b-control'].eq(g.speaker)&g['4b-control_status'].eq('ok')
        b=g['30b'].eq(g.speaker)&g['30b_status'].eq('ok')
        rows.append(dict(condition=kind,targets=len(g),meetings=g.meeting_id.nunique(),
                         identical_language_labels=int(g['4b-control'].eq(g['30b']).sum()),
                         only_small=int((q&~b).sum()),only_large=int((~q&b).sum()),both_correct=int((q&b).sum()),
                         neither_correct=int((~q&~b).sum()),at_least_one_correct=int((q|b).sum())))
    csv(pd.DataFrame(rows),dst/'array_language_size_contrast.csv')
