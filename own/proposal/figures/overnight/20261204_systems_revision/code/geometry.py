"""Separate the effect of target spectra and of registered direction templates, including the center microphone."""
from shared import *
from channels import ev,profiles,masks,paths,load,inds,perpair,identify,A,distance,show
from statistics_revision import fold
import pandas as pd,numpy as np
def run():
    design=readj(RES/'channel_design.json');six=tuple(map(int,design['fixed']['6']));all7=tuple(range(7));rec=[];pool=[]
    joined=pd.read_csv(DATA/'condition_targets.csv')[KEY+['nearest_enrollment_gap_deg']]
    for mid,g in ev[ev.split=='eval_set'].groupby('meeting_id'):
        prof=profiles(mid,masks)
        for r in g.itertuples():
            spec=perpair(A.phat(load(paths(r),r.start_time,r.end_time)))
            for m in masks:
                energy=spec[inds[m]].sum(0);pred,margin=identify(energy,prof[m]);pool.append(dict(meeting_id=mid,utterance_id=r.utterance_id,mask=show(m),k=len(m),pred=pred,wrong=pred!=r.speaker,doa=energy.argmax()))
            main={}
            for target in (six,all7):
                energy=spec[inds[target]].sum(0);obs=energy.argmax()
                for reg in (six,all7):
                    pred,margin=identify(energy,prof[reg]);main[f'p{len(target)}{len(reg)}']=pred
                    main[f'm{len(target)}{len(reg)}']=margin
                main[f'target_doa{len(target)}']=obs
            main['correct_profile_shift_deg']=distance(prof[six][r.speaker],prof[all7][r.speaker])
            rec.append(dict(meeting_id=mid,utterance_id=r.utterance_id,speaker=r.speaker,**main))
    d=pd.DataFrame(rec).merge(joined,on=KEY,validate='one_to_one');d.to_csv(DATA/'geometry_crossed.csv',index=False)
    rows=[]
    for condition,g in [('all',d),('≤15°',d[d.nearest_enrollment_gap_deg<=15]),('>15°',d[d.nearest_enrollment_gap_deg>15])]:
        for a,b in [('p66','p67'),('p66','p76'),('p66','p77'),('p67','p77'),('p76','p77')]:
            old=g[a]!=g.speaker;new=g[b]!=g.speaker;fix=old&~new;harm=~old&new;delta,lo,hi=fold(g,fix.astype(int)-harm.astype(int),1)
            rows.append(dict(condition=condition,baseline=a,alternative=b,n=len(g),meetings=g.meeting_id.nunique(),base_errors=old.sum(),errors=new.sum(),fix=fix.sum(),harm=harm.sum(),gain=delta,low=lo,high=hi,changed_identity=g[a].ne(g[b]).sum(),median_target_shift=np.median(distance(g.target_doa6,g.target_doa7)),median_true_profile_shift=g.correct_profile_shift_deg.median()))
    pd.DataFrame(rows).to_csv(RES/'geometry_crossed.csv',index=False)
    g=pd.DataFrame(pool);g.to_csv(DATA/'all_masks_eval.csv.gz',index=False)
    v=pd.read_csv(DATA/'channel_dev_exhaustive.csv',dtype={'mask':str});select=[]
    for mid in ['all',*sorted(v.meeting_id.unique())]:
        tr=v if mid=='all' else v[v.meeting_id!=mid]
        for k,gg in tr.groupby('k'):
            rates=gg.groupby('mask').error.mean()
            def aperture(mask):
                coords=A.xy[[int(s) for s in mask]];return np.linalg.norm(coords[:,None]-coords,axis=2).max()
            best=min(rates.index,key=lambda m:(rates[m],-aperture(m),m))
            test=g[g['mask']==best];sae,lo,hi=fold(test,test.wrong,1)
            select.append(dict(held_dev_meeting=mid,k=k,selected=best,dev_sae=100*rates[best],eval_sae=sae,low=lo,high=hi,n=len(test)))
    pd.DataFrame(select).to_csv(RES/'geometry_selection_stability.csv',index=False)
    rates=g.groupby(['k','mask'],as_index=False).agg(n=('wrong','size'),errors=('wrong','sum'),sae=('wrong','mean'));rates['sae']*=100;rates.to_csv(RES/'all_fixed_masks.csv',index=False)
if __name__=='__main__':run()
