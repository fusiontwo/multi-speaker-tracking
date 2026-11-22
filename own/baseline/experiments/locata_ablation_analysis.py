"""Frozen channel ablations and separate post-hoc development contract diagnosis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl
from experiments.locata_analysis import score_records,bootstrap
from experiments.figures import plt,save


def main():
    root=Path('results/metrics/phasecoder_locata_ablation');rows=[];scores=[]
    for name in ['first2','first4','first8','full12','zero_MPE8']:
        if name=='first8':
            paths=[p for split in ['dev','eval'] for p in Path('results/metrics/phasecoder_locata',split).glob('task*.jsonl')]
        else:paths=list((root/name).glob('*.jsonl'))
        records=[dict(r,profile=name) for p in paths for r in read_jsonl(p)]
        score=score_records(records);scores.extend(score)
        f=pd.DataFrame(score)
        for split in ['dev','eval']:
            g=f[(f.split==split)&(f.vad_profile=='majority')&(f.decoder=='paper_eq11')&(f.active_source_count>0)]
            rows.append(dict(profile=name,split=split,frames=len(g),recordings=g.recording.nunique(),
                abstention=bootstrap(g,'abstention'),Acc_at_10=bootstrap(g,'correct_at_10'),
                conditional_MAE=bootstrap(g,'nearest_active_source_error_degrees')))
    write_jsonl(root/'frame_scores.jsonl',scores)
    diagnostic=pd.DataFrame(read_jsonl('results/metrics/phasecoder_locata_contract_dev/frame_scores.jsonl'))
    diagnostic=diagnostic[diagnostic.active_source_count>0]
    diagnosis=[]
    for (mode,grid),g in diagnostic.groupby(['mode','grid']):
        diagnosis.append(dict(mode=mode,grid=grid,n=len(g),recordings=g.recording.nunique(),
            correct=int(g.correct.sum()),abstention_count=int(g.abstention.sum()),
            accuracy=bootstrap(g,'correct'),abstention=bootstrap(g,'abstention'),
            conditional_MAE=bootstrap(g,'nearest_error'),posthoc=True,split='dev'))
    summary=dict(status='completed_frozen_input_ablations_with_separate_posthoc_dev_diagnostic',
        ablations=rows,contract_diagnostic=diagnosis,
        interpretation='Frozen unsigned-grid accuracy is zero throughout. It cannot be interpreted as physical localization failure until the training label/input contract is verified. Development-only gain and signed-grid diagnosis supports, but does not prove, a contract mismatch.',
        model_contract_findings=dict(original_MPE_order='jnp.repeat(each microphone embedding, num_frames)',
            flattened_audio_order='frame-major, microphone-minor',
            original_MPE_assigned_to_matching_microphone_fraction=float((np.repeat(np.arange(8),33)==np.tile(np.arange(8),33)).mean()),
            treatment='Original implementation retained; no corrected-MPE result claimed'),
        timing_limit='Sequential model profiles, but plotting/analysis overlapped the beginning of the ablation job; all CPU times are execution evidence, not a controlled speed ranking')
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    table=[];fig,axes=plt.subplots(1,2,figsize=(7.05,2.85),gridspec_kw={'width_ratios':[1.25,1]})
    labels=['2*','4','8','12*','8 / zero MPE'];names=['first2','first4','first8','full12','zero_MPE8']
    for split,color,marker in [('dev','#0072B2','o'),('eval','#D55E00','s')]:
        for i,name in enumerate(names):
            row=next(r for r in rows if r['split']==split and r['profile']==name);m=row['abstention']
            axes[0].errorbar(i+(-.06 if split=='dev' else .06),100*m['mean'],
                yerr=[[100*(m['mean']-m['low'])],[100*(m['high']-m['mean'])]],fmt=marker,color=color,capsize=2,label=split.capitalize() if i==0 else None)
            table.append(dict(panel='input_ablation',split=split,profile=name,metric='no_source_fraction',**m))
    axes[0].set(xticks=range(5),xticklabels=labels,ylim=(-3,103),ylabel='No-source predictions on speech (%)',xlabel='Input microphones / encoding');axes[0].legend(frameon=False)
    modes=['original_gain','shared_peak_gain'];x=np.arange(2)
    for k,(grid,color,label) in enumerate([('readme_0_360','#A7B3BF','0–360° grid'),('signed_grid_hypothesis','#009E73','Signed-grid hypothesis')]):
        vals=[next(d for d in diagnosis if (d['mode'],d['grid'])==(mode,grid)) for mode in modes]
        means=np.array([d['accuracy']['mean'] for d in vals])*100
        bars=axes[1].bar(x+(k-.5)*.3,means,width=.3,color=color,label=label)
        for i,(bar,d) in enumerate(zip(bars,vals)):
            m=d['accuracy'];axes[1].errorbar(bar.get_x()+bar.get_width()/2,means[i],
                yerr=[[100*(m['mean']-m['low'])],[100*(m['high']-m['mean'])]],fmt='none',ecolor='#253746',capsize=2,lw=.8)
            table.append(dict(panel='posthoc_dev_diagnostic',split='dev',profile=modes[i]+'/'+grid,metric='accuracy',**m))
    axes[1].set(xticks=x,xticklabels=['Native gain','Shared gain'],ylim=(-3,103),ylabel='Nearest-source Acc@10° (%)',title='Post-hoc dev diagnosis · n=81')
    axes[1].legend(frameon=False,fontsize=7,loc='upper left')
    for ax in axes:ax.grid(axis='y',alpha=.15)
    fig.tight_layout()
    save(fig,'phasecoder_locata_contract_diagnostic',
        'Released-checkpoint contract diagnosis, not reproduced paper performance. Left: no-source output on majority-VAD speech frames under predeclared channel/MPE input ablations; stars mark counts outside the trained 3–8 range. '
        'Eight-channel zero-MPE retains multichannel magnitude and phase. Original unsigned-grid accuracy is zero for all profiles, so abstention alone is not localization success. '
        'Right: explicitly post-hoc development-only diagnostic after inspecting failed baseline outputs. One common peak gain per retained recording preserves interchannel timing/level ratios; a hypothetical signed grid follows the range of Appendix B atan2 but is not a verified training label map. '
        'The combination gives 66/81 correct frames, while no-source predictions fall from 74 to 3. Both original and alternative results remain saved; no eval rerun or replacement of the baseline is made. '
        'Whiskers use 2,000 recording-cluster bootstrap replicates, with only five dev recordings. These results identify a reproduction-contract uncertainty, not a new system advantage.',pd.DataFrame(table))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
