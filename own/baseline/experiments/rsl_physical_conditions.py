"""Compare native PhaseCoder direction estimates across author-labelled acoustic conditions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.figures import plt, save as save_figure
from experiments.rsl_test_localization import ROOT, RELEASE, inventory
from scripts.serial_experiments import save


CONFIG=Path('configs/rsl_interference_conditions.json')
OUT=ROOT/'original_conditions'


def circular_error(a,b):
    return np.abs((a-b+180)%360-180)


def main():
    cfg=json.loads(CONFIG.read_text())
    release=json.loads((RELEASE/'complete.json').read_text())
    if digest(cfg['metadata'])!=cfg['metadata_sha256'] or digest(RELEASE/'members.jsonl')!=release['inventory_sha256']:
        raise ValueError('Original condition metadata or verified inventory changed')
    with (RELEASE/'members.jsonl').open() as f:
        readme=[r for r in map(json.loads,f) if r['path']=='RSL2019/test_data/Readme.txt']
    if len(readme)!=1 or readme[0]['sha256']!=cfg['metadata_sha256']:
        raise ValueError('Condition metadata does not belong to the original archive')
    native=ROOT/'whole_test_directory.json'
    scores=json.loads(native.read_text())
    if not scores['source_archive_complete']:raise ValueError('Partial test inference')
    OUT.mkdir(exist_ok=True)
    rows=[]
    for member in inventory():
        folder=ROOT/Path(member['path']).stem
        data=json.loads((folder/'complete.json').read_text())
        if data['input_sha256']!=member['sha256'] or data['tag'] not in cfg['conditions']:
            raise ValueError('Unknown original condition or waveform')
        for output in data['outputs']:
            path=folder/(output['mode']+'.npz')
            if digest(path)!=output['sha256']:raise ValueError('Changed native predictions')
            with np.load(path) as f:
                active=f['vad_fraction']>=.5
                azi=f['azimuth'][active].argmax(1)
            real=azi!=37;angle=-180+10*azi[real];target=data['azimuth_deg']
            err=circular_error(angle,target);noise=circular_error(angle,cfg['babble_azimuth_deg'])
            tol=cfg['direction_tolerance_deg']
            rows.append(dict(recording=folder.name,distance_m=data['distance_m'],target_deg=target,
                target_to_noise_deg=circular_error(target,cfg['babble_azimuth_deg']),tag=data['tag'],condition=cfg['conditions'][data['tag']],
                gain=output['mode'],frames=len(azi),abstentions=int((~real).sum()),correct=int((err<=tol).sum()),
                at_noise_direction=int((noise<=tol).sum()),sum_angle_error_deg=err.sum(),native_sha256=output['sha256']))
    all_files=pd.DataFrame(rows)
    if all_files.recording.nunique()!=scores['recordings']:raise ValueError('Incomplete test set')
    totals=[]; comparisons=[];babble=[]
    axes=['distance_m','target_deg']
    for mode,frame in all_files.groupby('gain'):
        baseline=next(x for x in scores['profiles'] if x['profile']==mode)
        if frame.frames.sum()!=baseline['active_frames'] or frame.abstentions.sum()!=baseline['abstentions']:
            raise ValueError('Activity denominator changed')
        if not np.isclose(frame.correct.sum()/frame.frames.sum(),baseline['signed_accuracy10']):
            raise ValueError('Original angular score changed')
        for tag,group in frame.groupby('tag'):
            n=group.frames.sum(); abst=group.abstentions.sum()
            totals.append(dict(gain=mode,tag=tag,condition=cfg['conditions'][tag],recordings=len(group),active_frames=int(n),
                abstentions=int(abst),acc10=group.correct.sum()/n,abstention_rate=abst/n,
                conditional_MAE_deg=group.sum_angle_error_deg.sum()/(n-abst) if n>abst else None))
        # Sum within each physical position in case the archive has more than one take.
        pos=frame.groupby([*axes,'tag'])[['frames','correct','at_noise_direction']].sum()
        pos['accuracy']=pos.correct/pos.frames
        pos['noise_direction_rate']=pos.at_noise_direction/pos.frames
        accuracy=pos.accuracy.unstack('tag')
        for tag in ['t2','t3','t4']:
            matched=accuracy[['t1',tag]].dropna()
            difference=(matched[tag]-matched.t1).to_numpy()
            rng=np.random.default_rng(cfg['seed'])
            boots=difference[rng.integers(0,len(difference),(cfg['bootstrap_positions'],len(difference)))].mean(1)
            comparisons.append(dict(gain=mode,tag=tag,condition=cfg['conditions'][tag],matched_positions=len(matched),
                mean_clean=matched.t1.mean(),mean_condition=matched[tag].mean(),delta_pp=100*difference.mean(),
                low_pp=100*np.quantile(boots,.025),high_pp=100*np.quantile(boots,.975)))
        noise_rate=pos.noise_direction_rate.unstack('tag')[['t1','t2']].dropna()
        direction=circular_error(noise_rate.index.get_level_values('target_deg').to_numpy(),cfg['babble_azimuth_deg'])
        usable=noise_rate[direction>2*cfg['direction_tolerance_deg']]
        delta=(usable.t2-usable.t1).to_numpy()
        draws=np.random.default_rng(cfg['seed']).integers(0,len(usable),(cfg['bootstrap_positions'],len(usable)))
        babble.append(dict(gain=mode,positions=len(usable),eligible_angle_range_deg=[float(direction[direction>2*tol].min()),float(direction[direction>2*tol].max())],
            clean_rate=usable.t1.mean(),babble_rate=usable.t2.mean(),delta_pp=100*delta.mean(),
            CI95_pp=(100*np.quantile(delta[draws].mean(1),[.025,.975])).tolist()))
    fp=OUT/'recording_counts.csv';all_files.to_csv(fp,index=False)
    df=pd.DataFrame(comparisons)
    fig,ax=plt.subplots(figsize=(5.7,2.8),layout='constrained')
    for shift,mode,label,marker,col in [(-.11,'raw','Original PCM','o','#205a70'),(.11,'common_peak','Common peak','s','#a45f40')]:
        g=df[df.gain==mode].set_index('tag').loc[['t2','t3','t4']]
        ax.errorbar(g.delta_pp,np.arange(3)+shift,xerr=np.stack([np.maximum(0,g.delta_pp-g.low_pp),np.maximum(0,g.high_pp-g.delta_pp)]),
            label=label,color=col,fmt=marker,ms=5,capsize=2.5)
    ax.axvline(0,color='#69636a',lw=.8);ax.grid(axis='x',alpha=.22);ax.set_yticks(range(3),['Phone babble','Cardboard','Laptop'])
    ax.invert_yaxis();ax.set_xlabel('Change in azimuth Acc@10 vs. undisturbed (percentage points)')
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=2,frameon=False,fontsize=8)
    name='rsl2019_physical_condition_differences'
    save_figure(fig,name,'Direction accuracy on the complete RSL2019 test directory using original PhaseCoder weights and the registered signed-angle diagnostic. Each difference compares a condition to undisturbed playback at the same nominal target azimuth and distance. Every matched position has equal weight. Intervals resample positions 4,000 times. The same native microphone ordering, raw-channel VAD and 250 ms model frame clock are used throughout. The corpus README identifies the three disturbances. Input gain is either original or jointly scaled over all microphones.',df)
    save(OUT/'summary.json',dict(recordings=scores['recordings'],totals=totals,matched=comparisons,noise_direction=babble,
        native_sha256=digest(native),metadata_sha256=digest(cfg['metadata']),source_sha256=digest(RELEASE/'complete.json'),
        record_sha256=digest(fp),config_sha256=digest(CONFIG),code_sha256=digest(__file__),figure=name,scope=cfg['protocol']))


if __name__=='__main__':
    main()
