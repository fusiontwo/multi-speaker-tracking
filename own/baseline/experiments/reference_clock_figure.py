"""Measured reference-timing diagnostics, including failed fit coverage."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,digest
from experiments.figures import plt,save


def condition(name):
    if '_0.0_' in name:return '0L' if 'sil2.9' in name else '0S'
    return 'OV'+name.split('_')[2].split('.')[0]


def main():
    root=Path('results/metrics/libricss_reference_clock_v2')
    summary=json.loads((root/'summary.json').read_text())
    rows=read_jsonl(root/'windows.jsonl')
    fitted={r['session']:r for r in summary['recording_results'] if r['status']=='measured'}
    validation=[r for r in rows if r['partition']=='validation' and 'affine_residual_samples' in r]
    data=[];speakers=[]
    for r in rows:
        entry=dict(r,condition=condition(r['session']))
        entry['apparent_drift_ppm']=fitted.get(r['session'],{}).get('model',{}).get('apparent_drift_ppm')
        data.append(entry)
    for record in fitted.values():
        speakers.extend(dict(session=record['session'],condition=condition(record['session']),**r) for r in record['speakers'])
    pd.DataFrame(speakers).to_csv('results/tables/reference_clock_speakers.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.85))
    order=['0L','0S','OV10','OV20','OV30','OV40']
    points={condition(name):r['model']['apparent_drift_ppm'] for name,r in fitted.items()}
    for i,label in enumerate(order):
        if label in points:
            axes[0].bar(i,points[label],width=.62,color='#0072B2',edgecolor='white')
            axes[0].text(i,points[label]+.4,f'{points[label]:.2f}',ha='center',fontsize=7)
        else:
            axes[0].text(i,.8,'No fit',ha='center',fontsize=7,color='#666666')
    axes[0].set(xticks=range(6),xticklabels=order,ylim=(0,19),xlim=(-.6,5.6),xlabel='LibriCSS development condition',
        ylabel='Apparent timing drift (ppm)',title='(a) Timing-rate fit')
    axes[0].grid(axis='y',alpha=.18)
    distributions={}
    for key,label,color in [('fixed_residual_samples','Fixed delay','#777777'),('affine_residual_samples','Affine delay','#0072B2')]:
        values=np.sort(np.abs([r[key] for r in validation])/16.)
        axes[1].step(values,np.arange(1,len(values)+1)/len(values),where='post',label=label,color=color)
        distributions[key]=dict(median_samples=float(np.median(values)*16),p95_samples=float(np.quantile(values,.95)*16))
    axes[1].axvline(.125,color='#D55E00',linestyle='--',linewidth=1.,label='2 samples')
    axes[1].set(xscale='log',xlim=(.00001,60),ylim=(0,1.02),xlabel='Absolute alignment residual (ms)',
        ylabel='Cumulative probability',title=f'(b) Validation residuals (n={len(validation)})')
    axes[1].grid(alpha=.18);axes[1].legend(frameon=False,fontsize=7,loc='lower right')
    fig.tight_layout(w_pad=1.8)
    caption=('Development-only playback-reference timing audit using 1,103 disjoint solo windows from six LibriCSS mini-sessions in the same parent session. '
        'Alternating chronological windows within each speaker supply calibration or validation. One common affine timing rate and speaker-specific delays are fitted only on calibration windows. '
        'The 0L recording lacks sufficient qualifying calibration for at least one speaker and is not fitted. '
        'Panel (b) compares the same 464 validation windows in the other five recordings; 77 validation windows in 0L are excluded from both curves. '
        'The dashed line marks the two-sample 95th-percentile criterion; the additional per-speaker median criterion is half a sample. '
        'Four of 40 fitted speaker-recording pairs pass both criteria, but none of six recordings has a complete accepted reference alignment. '
        'A fitted timing rate is not an independently measured hardware clock rate. No waveform, model prediction or Test input was modified, and no SI-SDR/SDR is reported. '
        'There is one parent session; these curves are descriptive and have no population confidence interval.')
    save(fig,'libricss_reference_clock',caption,pd.DataFrame(data))
    result=dict(validation_windows=len(validation),all_validation_windows=sum(r['partition']=='validation' for r in rows),
        fitted_recordings=len(fitted),accepted_recordings=summary['accepted_recordings'],
        accepted_speaker_recordings=sum(r['accepted_for_sample_alignment'] for r in speakers),
        fitted_speaker_recordings=len(speakers),residuals=distributions,
        source_summary_sha256=digest(root/'summary.json'),generator_sha256=digest(__file__))
    (root/'figure_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
