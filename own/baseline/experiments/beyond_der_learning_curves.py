"""Measured development trajectories; no Test input or cross-loss ranking."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl
from experiments.figures import save


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--profiles',nargs='+',default=['baseline','hybrid_alpha1'])
    args=parser.parse_args()
    labels={'baseline':'Baseline','hybrid_alpha1':r'Hybrid $\alpha=1$',
            'hybrid_alpha2':r'Hybrid $\alpha=2$ (warm start)'}
    colors={'baseline':'#5F6B73','hybrid_alpha1':'#0072B2','hybrid_alpha2':'#D55E00'}
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8),layout='constrained')
    rows=[];sources={}
    for profile in args.profiles:
        folder=Path('checkpoints')/('beyond_der_local_'+profile)
        completion=json.loads((folder/'completion.json').read_text())
        assert completion['status']=='completed_150_epoch_local_training' and completion['epochs']==150
        trace=read_jsonl(folder/'training.jsonl')
        assert [r['epoch'] for r in trace]==list(range(1,151))
        retained=json.loads((folder/'validation_index.json').read_text())
        chosen={int(Path(r['path']).stem.split('_')[-1]) for r in retained}
        assert len(chosen)==10
        for path in [folder/'training.jsonl',folder/'completion.json',folder/'validation_index.json']:
            sources[str(path)]=digest(path)
        values=[]
        for row in trace:
            path=folder/f'validation_{row["epoch"]:03d}.json'
            validation=json.loads(path.read_text());assert len(validation)==61
            sources[str(path)]=digest(path)
            mae=float(np.mean([abs(v['estimated_count']-v['reference_count']) for v in validation]))
            values.append(mae)
            rows.append(dict(profile=profile,epoch=row['epoch'],development_DER=row['validation_der'],
                development_first_stop_count_MAE=mae,selected_for_averaging=row['epoch'] in chosen,
                objective_specific_training_loss=row['mean_loss'],epochs_in_prior_stage=150 if profile=='hybrid_alpha2' else 0))
        epochs=np.array([r['epoch'] for r in trace]);der=np.array([r['validation_der'] for r in trace])*100
        axes[0].plot(epochs,der,color=colors[profile],label=labels[profile],lw=1.2,alpha=.9)
        axes[0].scatter(epochs[np.isin(epochs,list(chosen))],der[np.isin(epochs,list(chosen))],
                        s=20,color=colors[profile],marker='s',edgecolors='white',linewidths=.5,zorder=4)
        axes[1].plot(epochs,values,color=colors[profile],label=labels[profile],lw=1.2)
    for ax in axes:
        ax.set_xlabel('Epoch within this training stage');ax.grid(axis='y',alpha=.18);ax.set_xlim(1,150)
    axes[0].set_ylabel('Development DER (%)')
    axes[1].set_ylabel('Development count MAE (speakers)')
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='outside upper center',ncols=len(args.profiles),
               frameon=False,fontsize=7)
    tag='triple' if len(args.profiles)==3 else 'pair'
    name='beyond_der_local_learning_'+tag
    save(fig,name,'Complete 150-epoch development trajectories for local full-size EEND-TA training on 128 training recordings and 61 separate development recordings. Squares identify the ten lowest-development-DER checkpoints retained for averaging; no Test metric selects a checkpoint or stopping time. Count MAE uses estimated first-stop counts. Hybrid alpha=2, when present, has an additional alpha=1 warm-start stage and therefore more total training. One seed is shown; lines are measured epoch values, not confidence bands. The original 80,000-hour pretraining is unavailable. Objective-specific training losses are retained in the CSV and are not compared as a common performance scale.',pd.DataFrame(rows))
    Path('results/logs/'+name+'.json').write_text(json.dumps(dict(status='completed_measured_development_trajectories',
        profiles=args.profiles,source_hashes=sources,generator_sha256=digest(__file__),test_data_read=False),indent=2)+'\n')
    print(name,flush=True)


if __name__=='__main__':main()
