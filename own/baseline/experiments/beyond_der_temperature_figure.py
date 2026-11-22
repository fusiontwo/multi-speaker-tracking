"""Measured development-calibration transfer, including unfavorable outcomes."""
import json
from pathlib import Path
import pandas as pd
from experiments.figures import plt, save
from evaluation.io import digest


def main():
    root=Path('results/metrics/beyond_der_temperature/evaluation')
    summary=json.loads((root/'summary.json').read_text())
    labels={'baseline':'Decoupled','hybrid_alpha1':r'Hybrid $\alpha=1$','hybrid_alpha2':r'Hybrid $\alpha=2$'}
    colors={'baseline':'#656D78','hybrid_alpha1':'#0072B2','hybrid_alpha2':'#D55E00'}
    fig,axes=plt.subplots(2,2,figsize=(7.05,4.25),sharex=True)
    rows=[]
    for col,dataset in enumerate(['notsofar','libricss']):
        subset=[r for r in summary['summary'] if r['dataset']==dataset]
        for i,r in enumerate(subset):
            delta=r['Brier_delta'];lo,hi=r['Brier_delta_cluster_CI95']
            axes[0,col].errorbar(i,delta,yerr=[[delta-lo],[hi-delta]],fmt='o',ms=5,
                color=colors[r['profile']],capsize=3,lw=1.3)
            ece=r['after']['ECE_equal_width_10_bins']-r['before']['ECE_equal_width_10_bins']
            axes[1,col].bar(i,ece,width=.5,color=colors[r['profile']],edgecolor='white')
            rows.append(dict(dataset=dataset,profile=r['profile'],recordings=r['recordings'],
                parent_clusters=r['independent_parent_clusters'],temperature=r['temperature'],
                Brier_before=r['before']['Brier'],Brier_after=r['after']['Brier'],Brier_delta=delta,
                Brier_delta_CI_low=lo,Brier_delta_CI_high=hi,
                ECE_before=r['before']['ECE_equal_width_10_bins'],ECE_after=r['after']['ECE_equal_width_10_bins'],ECE_delta=ece))
        for row in range(2):
            axes[row,col].axhline(0,color='#20272B',ls='--',lw=.9,zorder=0)
            axes[row,col].grid(axis='y',alpha=.16)
            axes[row,col].set_xticks(range(3),[labels[r['profile']] for r in subset])
            axes[row,col].set_xlim(-.5,2.5)
        axes[0,col].set(title=f'{dataset.upper()} (n={subset[0]["recordings"]})',ylim=(-.082,.038))
        axes[1,col].set(ylim=(-.075,.035),xlabel='Local training objective')
    axes[0,0].set_ylabel('Change in Brier')
    axes[1,0].set_ylabel('Change in ECE')
    fig.suptitle('Development-fitted confidence does not transfer uniformly',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.96))
    name='beyond_der_development_calibration_transfer'
    save(fig,name,'Development-fitted temperature calibration of nine ordered speaker-existence queries in three locally trained full-size EEND-TA models. Each scalar temperature is fitted only on 61 MCoRec/NOTSOFAR development recordings. Evaluation uses 129 NOTSOFAR meetings and 54 LibriCSS recordings (nine parent sessions); all corresponding raw predictions are unchanged. Negative changes are favorable. Top: paired Brier differences with 95% whole-parent bootstrap intervals (2,000 draws), retaining dependence among the nine queries and recordings within each parent. Bottom: descriptive ten-bin ECE differences without uncertainty bars. Baseline Brier deteriorates on both datasets despite improved development NLL; both hybrid models improve LibriCSS Brier while ECE worsens. Positive temperature preserves every 0.5 first-stop decision. These are count-rank confidence results, not speaker identity, utterance recovery or original-paper reproduction. Original pretraining is absent and the follow-up was designed after previous uncalibrated Test analyses.',pd.DataFrame(rows))
    (root/'figure.json').write_text(json.dumps(dict(name=name,source_summary_sha256=digest(root/'summary.json'),
        generator_sha256=digest(__file__),artifacts={str(p):digest(p) for p in [
            *[Path('results/figures')/(name+suffix) for suffix in ['.pdf','.svg','.png','.caption.txt']],
            Path('results/tables')/(name+'.csv')]}),indent=2)+'\n')


if __name__=='__main__':main()
