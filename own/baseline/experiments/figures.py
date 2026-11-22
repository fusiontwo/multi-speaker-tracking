"""Measured-only research figures. PDF/SVG vectors and 600 dpi PNG + CSV + caption."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from evaluation.io import read_jsonl
OUT=Path('results/figures');TAB=Path('results/tables')
COLORS={'magnitude':'#656D78','IPD':'#0072B2','ILD':'#D55E00','SCM':'#009E73'}
LABELS={'magnitude':'Magnitude (1 ch)','IPD':'IPD (7 ch)','ILD':'ILD (7 ch)','SCM':'SCM (7 ch)'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,'axes.axisbelow':True})
CAPTIONS={}
def save(fig,name,caption,data):
    OUT.mkdir(parents=True,exist_ok=True);TAB.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',pad_inches=.05,dpi=600)
    data.to_csv(TAB/f'{name}.csv',index=False);(OUT/f'{name}.caption.txt').write_text(caption+'\n');CAPTIONS[name]=caption
    index={p.name.removesuffix('.caption.txt'):p.read_text().strip() for p in sorted(OUT.glob('*.caption.txt'))}
    (OUT/'captions.json').write_text(json.dumps(index,indent=2));plt.close(fig)
def ci(data,value='correct',cluster='leakage_group'):
    groups=[g[value].to_numpy(float) for _,g in data.groupby(cluster)];mean=data[value].mean()
    if len(groups)<2:return mean,None,None
    rng=np.random.default_rng(2026);means=[]
    for _ in range(2000):
        sample=rng.integers(len(groups),size=len(groups));means.append(sum(groups[i].sum() for i in sample)/sum(len(groups[i]) for i in sample))
    lo,hi=np.quantile(means,[.025,.975]);return mean,float(lo),float(hi)
def main():
    df=pd.DataFrame(read_jsonl('results/metrics/spatial_probe.jsonl'))
    full=df[((df.feature=='magnitude')&(df.channels==1))|((df.feature!='magnitude')&(df.channels==7))].copy()
    full['error']=1-full.correct.astype(float);summary=[]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.65),sharey=True)
    for ax,(dataset,g) in zip(axes,full.groupby('dataset')):
        for j,feature in enumerate(COLORS):
            x=g[g.feature==feature];m,lo,hi=ci(x)
            summary.append(dict(dataset=dataset,feature=feature,accuracy=m,ci_low=lo,ci_high=hi,n=len(x),independent_clusters=x.leakage_group.nunique(),enrollment_coverage=x.enrolled.mean()))
            ax.bar(j,100*m,color=COLORS[feature],width=.64,edgecolor='white',hatch=['','//','..','xx'][j],label=LABELS[feature])
            if lo is not None:ax.errorbar(j,100*m,yerr=[[100*(m-lo)],[100*(hi-m)]],fmt='none',ecolor='#222222',capsize=3,lw=1)
            ax.text(j,100*(hi if hi is not None else m)+3,f'{100*m:.1f}',ha='center',fontsize=8)
        n=g.utterance_id.nunique();k=g.leakage_group.nunique();ax.set(title=f'{dataset.upper()} · n={n}, clusters={k}',xticks=range(4),xticklabels=['Mag.','IPD','ILD','SCM'],ylim=(0,100));ax.grid(axis='y',alpha=.18)
        ax.set_xlabel('Feature representation')
    axes[0].set_ylabel('Target identity accuracy (%)')
    fig.tight_layout()
    save(fig,'spatial_feature_diagnostic','Development-only, oracle-enrolled target-identity probe; this is not a trained-baseline ablation. Enrollment uses solo speech in the first half, and probes use at most two seconds of second-half utterances. Unknown speakers count as incorrect. Bars use seven channels except reference-channel magnitude. Error bars are 95% session-cluster bootstrap intervals (2,000 resamples); LibriCSS has one parent session, so its interval is not estimable. Features and classifier are defined in configs/spatial_probe.json.',pd.DataFrame(summary))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.65),sharey=True);overlap=[]
    for ax,(dataset,g) in zip(axes,full.groupby('dataset')):
        for feature in COLORS:
            points=[]
            for j,(low,high) in enumerate([(0,0),(0,.25),(.25,.5),(.5,1.)]):
                x=g[(g.feature==feature)&((g.overlap_ratio==0) if j==0 else ((g.overlap_ratio>low)&(g.overlap_ratio<=high)))]
                if not len(x):continue
                m,lo,hi=ci(x,value='error');points.append((j,100*m));overlap.append(dict(dataset=dataset,feature=feature,bin=j,low=low,high=high,n=len(x),error=m,ci_low=lo,ci_high=hi))
            if points:ax.plot(*np.asarray(points).T,marker={'magnitude':'o','IPD':'s','ILD':'^','SCM':'D'}[feature],color=COLORS[feature],label=feature if feature!='magnitude' else 'Magnitude')
        ax.set(title=dataset.upper(),xticks=range(4),xticklabels=['0','(0, .25]','(.25, .5]','(.5, 1]'],ylim=(0,100),xlabel='Whole-utterance overlap ratio');ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Target identity error (%)');axes[1].legend(frameon=False,fontsize=7);fig.tight_layout()
    save(fig,'overlap_identity_diagnostic','Target-identity error by ground-truth whole-utterance overlap, using the same development-only oracle-enrollment probe. Probe audio is truncated to at most two seconds, so whole-utterance overlap is an imperfect exposure measure. This metric is neither DER nor missed-speaker rate. Bin sizes and cluster confidence intervals are retained in the CSV; lines only guide the eye and imply no causal relationship.',pd.DataFrame(overlap))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7),sharey=True);subsets=[]
    for ax,(dataset,g) in zip(axes,df[df.feature=='IPD'].groupby('dataset')):
        g=g.copy();g['subset']=g.channel_subset.map(lambda z:','.join(map(str,z)))
        acc=g.groupby(['channels','subset']).correct.mean().reset_index()
        for j,nch in enumerate([2,4,7]):
            vals=acc[acc.channels==nch].correct.to_numpy()*100
            ax.scatter(np.full(len(vals),j)+np.linspace(-.13,.13,len(vals)),vals,s=20,color=COLORS['IPD'],alpha=.7,edgecolors='white',linewidths=.4)
            ax.plot([j-.2,j+.2],[np.median(vals)]*2,color='#222222',lw=1.5)
        for row in acc.to_dict('records'):row.update(dataset=dataset);subsets.append(row)
        ax.set(title=dataset.upper(),xticks=range(3),xticklabels=['2','4','7'],xlabel='Number of actual channels',ylim=(0,100));ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Target identity accuracy (%)');fig.tight_layout()
    save(fig,'channel_subset_diagnostic','IPD target-identity accuracy for every tested subset containing channel 0: six pairs, twenty four-channel subsets, and the full seven-channel array. Each dot is a measured subset and the horizontal tick is its median. No eight-channel condition is synthesized. These are within-session development probes with oracle enrollment; they do not establish a deployable channel-selection policy.',pd.DataFrame(subsets))
    # Only full-array features, stable ID ordering, all utterances shown.
    fig,axes=plt.subplots(2,1,figsize=(7.05,3.0));comp=[]
    for ax,(dataset,g) in zip(axes,full.groupby('dataset')):
        matrix=g.pivot(index='utterance_id',columns='feature',values='correct').reindex(columns=list(COLORS)).astype(float)
        ax.pcolormesh(np.arange(len(matrix)+1),np.arange(5),matrix.T,cmap=ListedColormap(['#ECEFF1','#0072B2']),vmin=0,vmax=1,rasterized=False)
        ax.invert_yaxis()
        ax.set(title=dataset.upper(),yticks=np.arange(4)+.5,yticklabels=['Mag.','IPD','ILD','SCM'],xlabel='Probe utterance (lexicographic ID order)')
        values=matrix.to_numpy();oracle=(values.sum(1)>0).mean();fixed=values.mean(0).max()
        for i,f in enumerate(COLORS):comp.append(dict(dataset=dataset,feature=f,n=len(values),successes=int(values[:,i].sum()),unique_correct=int(((values[:,i]==1)&(values.sum(1)==1)).sum()),oracle_any_accuracy=oracle,best_fixed_accuracy=fixed,oracle_gap=oracle-fixed))
        matrix.to_csv(TAB/f'feature_success_matrix_{dataset}.csv')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color='#0072B2',label='Correct identity'),Patch(color='#ECEFF1',label='Incorrect / not enrolled')],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.08));fig.tight_layout()
    save(fig,'feature_success_heatmap','Measured per-utterance target-identity success for four simple descriptors, not four baseline models. All probe utterances appear in fixed lexicographic order. Blue denotes a correct label; gray includes unenrolled speakers. The associated table reports feature complementarity and an evaluation-label oracle; neither is a missed-utterance recovery result.',pd.DataFrame(comp))
    # Dataset descriptions depend only on real annotations, with no model error claims.
    gt=pd.DataFrame(read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl'));gt=gt[(gt.split=='dev')&(gt.annotation_kind=='lexical')]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.65));data=[]
    for color,(dataset,g) in zip(['#0072B2','#D55E00','#009E73'],gt.groupby('dataset')):
        for ax,key in zip(axes,['duration','overlap_ratio']):
            values=np.sort(g[key].to_numpy());cdf=np.arange(1,len(values)+1)/len(values);ax.plot(values,cdf,color=color,label=f'{dataset.upper()} (n={len(g):,})')
            # Full observed distribution, no synthetic interpolation data.
            data.extend(dict(dataset=dataset,variable=key,value=v,cdf=p) for v,p in zip(values,cdf))
    axes[0].set(xscale='log',xlabel='Annotated utterance duration (s)',ylabel='Empirical cumulative probability',ylim=(0,1));axes[1].set(xlabel='Whole-utterance overlap ratio',ylim=(0,1));axes[1].legend(frameon=False,fontsize=7,loc='lower right')
    for ax in axes:ax.grid(alpha=.18)
    fig.tight_layout();save(fig,'dataset_characteristics','Empirical distributions of lexical utterance duration and overlap in the locally available development annotations. UEM governs scored overlap. These distributions describe annotation units, which differ across corpora; they are not speaker-miss measurements. All examples are real, and no model output is inferred.',pd.DataFrame(data))
    # save() updates the complete cross-experiment caption index.
    print(json.dumps(summary,indent=2));print(json.dumps(comp,indent=2))
if __name__=='__main__':main()
