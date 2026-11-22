"""Score microphone subsets against real RSL position labels and the original full-array decisions."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.figures import plt, save as save_figure
from experiments.rsl_channel_subsets import CFG, OUT, read
from scripts.serial_experiments import save


def decisions(azimuth, target, tolerance):
    classes=azimuth.argmax(axis=1)
    errors=np.abs((-180+10*classes-target+180)%360-180)
    abstained=classes==37
    return classes,(errors<=tolerance)&~abstained,errors[~abstained],abstained


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--first',action='store_true')
    first=args.parse_args().first
    cfg=read(CFG)
    roster=OUT/('first.json' if first else 'inference_complete.json')
    complete=read(roster)
    expected=1 if first else read(Path(cfg['source']))['recordings']
    if complete['recordings']!=expected or digest(OUT/'protocol_v2.json')!=complete['protocol_sha256']:
        raise ValueError('Incomplete native subset inference')
    names=[''.join(map(str,x)) for n in cfg['subset_sizes'] for x in combinations(cfg['physical_channels'],n)]
    exclusion=OUT/'unavailable_singletons.json'
    if complete['unavailable_sha256']:
        if digest(exclusion)!=complete['unavailable_sha256']:raise ValueError('Changed native singleton diagnostic')
        names=[name for name in names if name not in read(exclusion)['nonfinite_elements']]
    rows=[];frames=[];oracles=[]
    for key,sha in complete['receipts'].items():
        folder=OUT/key
        if digest(folder/'complete.json')!=sha:raise ValueError('Changed recording receipt')
        rec=read(folder/'complete.json')
        if set(rec['outputs'])!={n+'.npz' for n in names}:raise ValueError('Missing microphone subsets')
        with np.load(folder/'1234.npz') as z:
            fi=z['frames'];_,base,_,_=decisions(z['azimuth'],rec['target_deg'],cfg['direction_tolerance_deg'])
            embed=z['embedding'].astype('float64')
        valid=[];best=0
        meta=dict(recording=key,target_deg=rec['target_deg'],distance_m=rec['distance_m'],condition=rec['condition'])
        for name in names:
            file=folder/(name+'.npz')
            if digest(file)!=rec['outputs'][file.name]:raise ValueError('Changed subset heads')
            with np.load(file) as z:
                if not np.array_equal(z['frames'],fi):raise ValueError('Different active frames')
                classes,correct,errors,abstained=decisions(z['azimuth'],rec['target_deg'],cfg['direction_tolerance_deg'])
                heads=z['embedding'].astype('float64')
            scale=np.linalg.norm(embed,axis=1)*np.linalg.norm(heads,axis=1)
            if np.any(scale==0):raise ValueError('Undefined cosine for zero spatial embedding')
            cosine=np.einsum('ij,ij->i',embed,heads)/scale
            valid.append(correct);best=max(best,int(correct.sum()))
            assert int(correct.sum()-base.sum())==int((correct&~base).sum())-int((base&~correct).sum())
            rows.append(dict(**meta,subset=name,channels=len(name),active=len(fi),correct=int(correct.sum()),abstained=int(abstained.sum()),
                gained=int((correct&~base).sum()),lost=int((base&~correct).sum()),conditional_error_sum=float(errors.sum()),
                embedding_cosine_sum=float(cosine.sum()),seconds=rec['model_seconds'][name]))
            frames.append(pd.DataFrame(dict(**meta,subset=name,frame=fi,azimuth_class=classes,correct=correct.astype(int),
                full_correct=base.astype(int),cosine_to_full=cosine)))
        oracles.append(dict(**meta,active=len(fi),full=int(base.sum()),best_single_subset_for_recording=best,
            best_per_frame=int(np.logical_or.reduce(valid).sum())))
    out=OUT/('scores_first' if first else 'scores');out.mkdir(exist_ok=True)
    data=pd.DataFrame(rows);f=out/'recordings.csv';data.to_csv(f,index=False)
    detailed=out/'decisions.csv.gz';pd.concat(frames,ignore_index=True).to_csv(detailed,index=False,compression={'method':'gzip','mtime':0})
    upper=pd.DataFrame(oracles);p=out/'oracle.csv';upper.to_csv(p,index=False)
    if first:
        save(out/'summary.json',dict(recordings=expected,actions=len(names),frames=int(upper.active.sum()),
            roster_sha256=digest(roster),source_sha256=digest(f),scope='First archive-named file only. Implementation verification.'))
        return
    pooled=[]
    for name,subset in data.groupby('subset',sort=False):
        bypos=subset.groupby(['target_deg','distance_m'])[['correct','active','gained','lost']].sum()
        arr=bypos.to_numpy();draw=np.random.default_rng(cfg['seed']).integers(0,len(arr),(4000,len(arr)))
        reps=arr[draw].sum(1);ci=100*np.quantile((reps[:,2]-reps[:,3])/reps[:,1],[.025,.975])
        n=int(subset.active.sum());correct=int(subset.correct.sum());abstained=int(subset.abstained.sum())
        pooled.append(dict(subset=name,channels=len(name),active=n,correct=correct,acc10=correct/n,
            gained=int(subset.gained.sum()),lost=int(subset.lost.sum()),abstained=abstained,
            delta_pp=100*(subset.gained.sum()-subset.lost.sum())/n,delta_lo_pp=float(ci[0]),delta_hi_pp=float(ci[1]),
            mean_embedding_cosine=subset.embedding_cosine_sum.sum()/n,conditional_MAE_deg=float(subset.conditional_error_sum.sum()/(n-abstained)) if n>abstained else None,
            model_seconds=subset.seconds.sum()))
    measured=pd.DataFrame(pooled)
    full=next(v for v in read(Path(cfg['source']))['profiles'] if v['profile']=='raw')
    ctrl=measured[measured.subset=='1234'].iloc[0]
    if int(ctrl.active)!=full['active_frames'] or not np.isclose(ctrl.acc10,full['signed_accuracy10']) or int(ctrl.abstained)!=full['abstentions']:
        raise ValueError('Aggregate four-microphone result changed')
    # Every decision from every recording participates, with no reference-based selection at inference.
    bestfixed=measured.sort_values(['correct','subset'],ascending=[False,True]).iloc[0]
    fig,ax=plt.subplots(figsize=(6.5,3.4),layout='constrained')
    palette=['#715771','#b0783f','#45788b','#264d52']
    for count,group in measured.groupby('channels'):
        x=group.index.to_numpy()
        ax.errorbar(x,group.delta_pp,yerr=np.stack([np.maximum(0,group.delta_pp-group.delta_lo_pp),
            np.maximum(0,group.delta_hi_pp-group.delta_pp)]),fmt='o',capsize=2,ms=4,color=palette[count-1],label=f'{count} mic'+('s' if count>1 else ''))
    ax.axhline(0,color='#59595b',lw=.8);ax.set_xticks(np.arange(len(measured)),list(measured.subset),rotation=45,ha='right')
    ax.set_xlabel('Retained physical microphones (board labels)')
    ax.set_ylabel('Acc@10 change vs. full array\n(percentage points)');ax.grid(axis='y',alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False,fontsize=8)
    name='rsl2019_native_channel_subsets'
    save_figure(fig,name,'Signed-azimuth accuracy changes for all six microphone pairs, four triplets and the complete array on the 80 original RSL2019 test recordings. Each dot uses the same 12,220 active 250 ms frames and raw gain. Intervals resample nominal target positions with all four acoustic conditions retained. Channel numbers follow verified board labels. The released positional encoder produces nonfinite output for each singleton. The paper’s microphone-count ablation used a separate synthetic geometry set.',measured)
    save(out/'summary.json',dict(recordings=expected,positions=len(upper.groupby(['target_deg','distance_m'])),frames=int(upper.active.sum()),subsets=pooled,
        best_fixed_subset=str(bestfixed.subset),best_fixed_correct=int(bestfixed.correct),full_correct=int(upper.full.sum()),
        recording_oracle=int(upper.best_single_subset_for_recording.sum()),frame_oracle=int(upper.best_per_frame.sum()),
        roster_sha256=digest(roster),table_sha256=digest(f),oracle_sha256=digest(p),decisions_sha256=digest(detailed),figure=name,
        code_sha256=digest(__file__),scope=cfg['scope']))


if __name__=='__main__':
    main()
