"""Check confidence calibration and gain-switch damage using the 80 released RSL recordings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.figures import plt, save as save_figure
from experiments.rsl_test_localization import ROOT, inventory
from scripts.serial_experiments import save


OUT=ROOT/'confidence'


def read(path):
    return json.loads(path.read_text())


def scores(head, target):
    if head.shape[1]!=38 or not np.allclose(head.sum(1),1,atol=1e-5):
        raise ValueError('Expected original 37 angular probabilities and one no-source class')
    angles=-180+10*np.arange(37)
    choice=head.argmax(1)
    emitted=choice!=37
    signal=angles[np.minimum(choice,36)]
    radius=np.abs((angles[None,:]-signal[:,None]+180)%360-180)<=10
    confidence=np.sum(head[:,:37]*radius,axis=1,dtype='float64')
    confidence=np.clip(confidence,0,1)
    correct=emitted & (np.abs((signal-target+180)%360-180)<=10)
    return emitted,np.where(emitted,confidence,np.nan),correct


def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'whole_test_directory.json';parent=read(source)
    reg=ROOT/'gain_whole/summary.json';gains=read(reg)
    if not parent['source_archive_complete'] or parent['recordings']!=gains['recordings']:
        raise ValueError('Complete paired native scores required')
    rows=[]
    for member in inventory():
        name=Path(member['path']).stem;folder=ROOT/name;meta=read(folder/'complete.json')
        if meta['input_sha256']!=member['sha256']:raise ValueError('Changed source waveform')
        values={};clock=None
        for p in meta['outputs']:
            mode=p['mode'];file=folder/(mode+'.npz')
            if digest(file)!=p['sha256']:raise ValueError('Changed model head')
            with np.load(file) as native:
                active=np.flatnonzero(native['vad_fraction']>=.5)
                if clock is not None and not np.array_equal(active,clock):raise ValueError('Different active frames')
                clock=active;emitted,conf,ok=scores(native['azimuth'][active],meta['azimuth_deg'])
            values.update({mode+'_emitted':emitted,mode+'_confidence':conf,mode+'_correct':ok})
        rows.append(pd.DataFrame(dict(recording=name,condition=meta['tag'],distance_m=meta['distance_m'],target_deg=meta['azimuth_deg'],frame=clock,**values)))
    d=pd.concat(rows,ignore_index=True)
    if len(d)!=gains['frames'] or d.recording.nunique()!=parent['recordings'] or d.raw_correct.sum()!=gains['raw_correct'] or d.common_peak_correct.sum()!=gains['scaled_correct']:
        raise ValueError('Native decisions differ from the paired gain audit')
    ledger=OUT/'per_frame.csv.gz';d.to_csv(ledger,index=False,compression={'method':'gzip','mtime':0})
    bins=[];cal=[]
    for mode in ('raw','common_peak'):
        g=d[d[mode+'_emitted']]
        c=g[mode+'_confidence'];y=g[mode+'_correct']
        ids=np.minimum(np.floor(10*c).astype(int),9)
        for j in range(10):
            mask=ids==j
            if mask.any():
                bins.append(dict(mode=mode,bin_left=j/10,bin_right=(j+1)/10,frames=int(mask.sum()),mean_confidence=c[mask].mean(),accuracy=y[mask].mean()))
        ece=sum(r['frames']*abs(r['accuracy']-r['mean_confidence']) for r in bins if r['mode']==mode)/len(g)
        cal.append(dict(mode=mode,emitted=len(g),abstained=len(d)-len(g),ECE=ece,Brier=float(((c-y)**2).mean()),
            emitted_accuracy=y.mean(),mean_confidence=c.mean()))
    policies=[]
    for label,eligible in [('bypass',np.zeros(len(d),dtype=bool)),('switch all',np.ones(len(d),dtype=bool)),
        *[(f'p ≥ {t:.2f}',d.common_peak_confidence.ge(t)) for t in (.5,.75,.9,.95)],
        ('greater confidence',d.common_peak_emitted & (d.common_peak_confidence>d.raw_confidence.fillna(0)))]:
        use=np.asarray(eligible)
        predicted=np.where(use,d.common_peak_correct,d.raw_correct)
        gain=predicted & ~d.raw_correct
        loss=~predicted & d.raw_correct
        if int(gain.sum()-loss.sum())!=int(predicted.sum()-d.raw_correct.sum()):raise ValueError('Unbalanced outcome changes')
        cells=pd.DataFrame(dict(recording=d.recording,gain=gain,loss=loss,frames=1)).groupby('recording').sum().to_numpy()
        draw=np.random.default_rng(2026).integers(0,len(cells),(4000,len(cells)))
        boot=cells[draw].sum(1)
        ci=100*np.quantile((boot[:,0]-boot[:,1])/boot[:,2],[.025,.975])
        policies.append(dict(policy=label,switched=int(use.sum()),gained=int(gain.sum()),lost=int(loss.sum()),correct=int(predicted.sum()),
            delta_pp=100*(predicted.mean()-d.raw_correct.mean()),net_CI95_pp=ci.tolist()))
    bd=pd.DataFrame(bins)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.85),layout='constrained')
    axes[0].plot([0,1],[0,1],ls='--',lw=.8,color='#766f70')
    for (mode,label),color,marker in zip([('raw','Original PCM'),('common_peak','Common peak')],['#22637b','#ab5e35'],['o','s'],strict=True):
        sub=bd[bd['mode']==mode]
        axes[0].plot(sub.mean_confidence,sub.accuracy,marker=marker,color=color,lw=1,ms=3.5,label=label)
    axes[0].set(xlabel='Predicted probability within 10°',ylabel='Observed accuracy',xlim=(-.02,1.02),ylim=(-.02,1.02))
    axes[0].legend(frameon=False,fontsize=7)
    show=pd.DataFrame(policies).iloc[1:]
    y=np.arange(len(show));axes[1].plot(show.gained,y,'o',color='#246b70',ms=4.5,label='Newly correct')
    axes[1].plot(show.lost,y,'x',color='#a45130',ms=5.5,label='Newly incorrect')
    axes[1].set_yticks(y,show.policy);axes[1].invert_yaxis();axes[1].set_xlabel('Active frames (count)')
    axes[1].legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.24),ncols=2)
    for ax in axes:ax.grid(alpha=.18)
    name='rsl2019_confidence_and_damage'
    source_table=pd.concat([bd.assign(panel='reliability'),pd.DataFrame(policies).assign(panel='decision changes')],ignore_index=True)
    save_figure(fig,name,'Left, reliability of the model probability mass within a circular 10-degree neighborhood of its emitted direction; no-source predictions are reported separately. Right, changes in correct directions when a fixed confidence rule chooses between the original PCM and common peak predictions. Every rule uses the same two saved model outputs and all active frames. No confidence threshold was fitted to these results. The source table includes the number of examples in each confidence bin and the recovered and damaged frame counts.',source_table)
    pp=OUT/'policies.csv';pd.DataFrame(policies).to_csv(pp,index=False)
    save(OUT/'summary.json',dict(recordings=parent['recordings'],frames=len(d),calibration=cal,policies=policies,figure=name,
        frames_sha256=digest(ledger),policies_sha256=digest(pp),bins_sha256=digest(Path('results/tables')/(name+'.csv')),
        parent_sha256=digest(source),gain_sha256=digest(reg),code_sha256=digest(__file__),
        scope='Exploratory thresholds on already measured RSL2019 outputs, fixed before their comparison. Calibration is conditional on emitting a direction. '
              'Each scoring action has already evaluated both model inputs. This diagnostic cannot measure saved compute or word recovery. The signed-angle convention and local VAD apply.'))


if __name__=='__main__':
    main()
