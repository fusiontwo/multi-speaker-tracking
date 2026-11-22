"""Descriptive insertion/reappearance/concurrency analysis, no new thresholds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,digest
from experiments.figures import plt,save,ci


def main():
    path='results/failure_analysis/estimated_spatial_full_utterances.jsonl'
    frame=pd.DataFrame(read_jsonl(path));frame=frame[frame.split=='test'].copy();assert len(frame)==4479
    frame['appearance']=np.select([frame.first_appearance,frame.reappearance_gap<10,
        frame.reappearance_gap<30,frame.reappearance_gap<60],['First','<10','10–30','30–60'],default='≥60')
    assert frame[frame.first_appearance].reappearance_gap.isna().all()
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.0),gridspec_kw={'width_ratios':[1.6,1]});rows=[]
    for ax,field,levels,xlabel in [(axes[0],'appearance',['First','<10','10–30','30–60','≥60'],
        'First appearance / preceding\nsame-speaker silence (s)'),
        (axes[1],'concurrent_speaker_count',[1,2,3],'Maximum concurrent speakers\nin utterance')]:
        display_labels=list(levels)
        for key,offset,color,label in [('initial_miss',-.07,'#656D78','SC'),('utterance_level_miss',.07,'#0072B2','SC + spatial')]:
            points=[]
            for i,level in enumerate(levels):
                group=frame[frame[field]==level];assert len(group)
                mean,lo,hi=ci(group,value=key)
                points.append([i+offset,100*mean]);ax.vlines(i+offset,100*lo,100*hi,color=color,lw=1)
                if key=='initial_miss':display_labels[i]=f'{level}\n(n={len(group)})'
                rows.append(dict(factor=field,level=level,stage=label,n=len(group),parents=int(group.leakage_group.nunique()),
                    misses=int(group[key].sum()),miss_rate=float(mean),ci_low=lo,ci_high=hi,
                    median_duration=float(group.duration.median()),median_overlap=float(group.overlap_ratio.median())))
            ax.plot(*np.array(points).T,color=color,marker='o',ms=4,label=label)
        ax.set(xticks=range(len(levels)),xticklabels=display_labels,xlabel=xlabel,ylabel='Missed utterances (%)')
        ax.tick_params(axis='x',labelsize=6.5)
        ax.margins(y=.15);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.16)
        ax.legend(frameon=False,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.02),ncol=2)
    fig.tight_layout()
    save(fig,'estimated_spatial_turn_dynamics',
        'Descriptive activity misses on all 4,479 LibriCSS test utterances. Left: first annotated speaker appearances and subsequent turns grouped by the gap since the latest preceding utterance of the same speaker. First appearances have no assigned gap; gap bins are descriptive, not tuned recovery thresholds. Right: maximum reference concurrency over each utterance, not the recording-wide speaker count (always eight). '
        'SC and spatial-refined predictions use the same initial session-wide identity mapping and <5% mapped coverage criterion. Vertical intervals are 95% parent-session bootstrap intervals over nine parent clusters, with sample counts shown. Duration and overlap distributions differ between groups and are retained in the table; these associations do not isolate a causal insertion, memory or overlap effect.',pd.DataFrame(rows))
    out=Path('results/metrics/estimated_spatial_full/turn_dynamics.json')
    out.write_text(json.dumps(dict(utterances=len(frame),source_sha256=digest(path),analysis_sha256=digest(__file__),
        rows=rows,interpretation='Descriptive associations only; no causal adjustment or new policy fitting'),indent=2))
    print(f'Wrote {len(rows)} measured factor/stage cells.')


if __name__=='__main__':main()
