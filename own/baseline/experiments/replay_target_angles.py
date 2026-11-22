"""Compare registered slot geometry with actual target-to-nearest roster-member distance."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save


def distance(a,b):
    return abs((a-b+180)%360-180)


def analyze(root,prefix):
    source=root/'target_scores.jsonl'
    groups=defaultdict(list)
    for r in read_jsonl(source):groups[r['recording']].append(r)
    rows=[]
    for recording,records in sorted(groups.items()):
        angle=list(map(int,records[0]['location'].split('_')[-1].split('-')))
        speakers={r['slot']:angle[int(r['slot'][3:])] for r in records}
        if len(speakers)!=records[0]['source_count'] or len(speakers)<2:raise ValueError('Unexpected physical target roster')
        for r in records:
            gaps=[distance(speakers[r['slot']],v) for s,v in speakers.items() if s!=r['slot']]
            nominal=distance(angle[0],angle[1])
            if nominal!=r['nominal_gap']:raise ValueError('Released nominal geometry interpretation changed')
            rows.append(dict(recording=recording,session=r['session'],slot=r['slot'],roster=len(speakers),angle=speakers[r['slot']],
                nearest=min(gaps),nominal=nominal,overlap=r['overlap_bracket'],words=r['words'],errors=r['errors']))
    f=pd.DataFrame(rows)
    whole=root/'target_angles.csv';f.to_csv(whole,index=False)
    stats=[]
    for (over,gap),g in f.groupby(['overlap','nearest']):
        groups=g.groupby('session')[['errors','words']].sum().to_numpy()
        boot=groups[np.random.default_rng(2026).integers(0,len(groups),(2000,len(groups)))].sum(axis=1)
        lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
        stats.append(dict(overlap=over,gap=gap,n=len(g),dialogues=len(groups),words=int(g.words.sum()),errors=int(g.errors.sum()),
            WER=g.errors.sum()/g.words.sum(),lo=lo,hi=hi))
    points=pd.DataFrame(stats)
    fig,axes=plt.subplots(1,4,figsize=(7.25,2.55),layout='constrained',sharey=True)
    for ax,over in zip(axes,['0-25','25-50','50-75','75-100']):
        v=points[points.overlap==over].sort_values('gap')
        x=np.arange(len(v))
        ax.errorbar(x,100*v.WER,yerr=[100*(v.WER-v.lo).clip(lower=0),100*(v.hi-v.WER).clip(lower=0)],
            color='#356c80',marker='o',lw=1.0,capsize=2)
        ax.set_xticks(x,v.gap.astype(int));ax.set_title(over+'% overlap',fontsize=8);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Target-attributed WER (%)')
    fig.supxlabel('Nearest other target direction in the dialogue (degrees)',fontsize=9)
    save(fig,prefix+'_nearest_angle','Each point pools reference words for a target at its recorded azimuth and the nearest other member of the actual playback roster. Error bars resample source dialogues. Panels use the publisher overlap brackets. Three-speaker placements give the third target a different nearest neighbour from the separation between slots 0 and 1. Directions describe loudspeaker locations throughout a dialogue. They need not correspond to sources active at the same instant. The partial checkpoint, room response and seating configuration limit causal interpretation.',points)
    data=dict(target_streams=len(f),different_from_slots_0_1=int(f.nearest.ne(f.nominal).sum()),dialogues=f.session.nunique(),
        words=int(f.words.sum()),input_sha256=digest(source),ledger_sha256=digest(whole),
        figure_table_sha256=digest('results/tables/'+prefix+'_nearest_angle.csv'),code_sha256=digest(__file__))
    (root/'target_angle_summary.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    analyze(Path('results/metrics/patse_replay_transfer'),'replay_patse')
