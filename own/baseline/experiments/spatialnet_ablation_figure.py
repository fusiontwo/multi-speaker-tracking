"""Plot paired effects measured from the five registered inference interventions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.figures import plt, save
from evaluation.io import digest

ROOT=Path('results/metrics/spatialnet_representation_ablation')
TITLE='spatialnet_frozen_cue_ablation'
ACTIONS={'remove_IPD':'Remove IPD','remove_ILD':'Remove ILD','remove_cross_band':'Disable cross-band','remove_narrow_band':'Disable narrow-band'}


def main():
    data=json.loads((ROOT/'summary.json').read_text())
    frames=pd.read_csv(ROOT/'frame_predictions.csv')
    sources=pd.read_csv(ROOT/'source_scores.csv')
    for name,key in [('frame_predictions.csv','frames_sha256'),('source_scores.csv','sources_sha256'),('execution.jsonl','timings_sha256')]:
        if digest(ROOT/name)!=data[key]:
            raise ValueError('Ablation input changed: '+name)
    if len(frames.source.unique())!=9 or set(frames.split)!=set(['val']):
        raise ValueError('Probe validation scenes')
    entries=[]
    for row in data['acoustic']+data['probes']:
        action=row.get('representation',row.get('action'))
        if action not in ACTIONS:
            continue
        mode=row.get('readout','separation')
        if mode=='separation':
            selected=sources[sources.active_slots.le(2)].pivot(index=['source','start_sample','slot'],columns='action',values='gain')
            values=selected[action]-selected.full
        else:
            y=frames.concurrent
            values=100*((frames[action+'_'+mode]==y).astype(float)-(frames['full_refit']==y))
        factor=1 if mode=='separation' else 100
        if not np.isclose(values.mean(),factor*row['delta_vs_intact']):
            raise ValueError('Published score fails independent row aggregation')
        lower,upper=np.array(row['paired_scene_CI95'])*factor
        entries.append(dict(action=action,readout=mode,n=len(values),scenes=row.get('scenes',9),
                            difference=values.mean(),ci_low=lower,ci_high=upper))
    table=pd.DataFrame(entries)
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.85),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[1,1.24]})
    for ax,modes,xlabel,title in zip(axes,[['separation'],['same_full_readout','refit']],['SI-SDR change (dB)','Count accuracy change (pp)'],['Source reconstruction','Concurrent-speaker count']):
        ax.axvline(0,color='.52',lw=.85,ls='--')
        for j,mode in enumerate(modes):
            group=table[table.readout.eq(mode)].set_index('action').loc[list(ACTIONS)]
            y=np.arange(len(ACTIONS))+(0 if len(modes)==1 else (j-.5)*.29)
            color={'separation':'#165B76','same_full_readout':'#3A6594','refit':'#AB4B25'}[mode]
            ax.hlines(y,group.ci_low,group.ci_high,color=color,lw=1.55)
            ax.scatter(group.difference,y,s=23,color=color,marker=('o' if j==0 else 's'),zorder=3,label={'separation':'Separation','same_full_readout':'Fixed probe','refit':'Refit probe'}[mode])
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_yticks(range(len(ACTIONS)),ACTIONS.values())
        ax.grid(axis='x',color='.91',lw=.5);ax.set_ylim(3.55,-.55)
    axes[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,columnspacing=.8)
    nsrc=table[table.readout.eq('separation')].iloc[0]
    caption=(f'Paired changes from the intact 1,000-update SpatialNet-Small on seven physical microphone channels in the original NOTSOFAR simulation. '
             f'The left panel uses {int(nsrc.n)} reference-assigned source images across {int(nsrc.scenes)} validation scenes with one or two active targets. '
             f'The right panel uses {len(frames):,} labeled frames in nine validation scenes. Count probes were fitted on three separate training scenes. '
             'Intervals are 95% paired scene-bootstrap percentiles. Disabling residuals and modifying inter-channel cues at inference tests checkpoint sensitivity.')
    save(fig,TITLE,caption,table)
    result=dict(figure=TITLE,summary_sha256=digest(ROOT/'summary.json'),figure_data_sha256=digest('results/tables/'+TITLE+'.csv'),
                probe_frames=len(frames),capacity_matched_targets=int(nsrc.n),source_scenes=int(nsrc.scenes))
    (ROOT/'figure.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
