"""Plot every missed utterance-device instance and the measured gains and damages."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from evaluation.io import digest
from experiments.figures import plt, save
from scripts.serial_experiments import save as receipt

OUT = Path('results/recovery_oracle/notsofar_native_actions')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cohort', choices=['dev/scores','test/scores_first_pair','test/scores'])
    cohort = p.parse_args().cohort
    folder = OUT/cohort
    result = json.loads((folder/'summary.json').read_text())
    if digest(folder/'initial_misses.csv.gz') != result['matrix_sha256']:
        raise ValueError('Changed source matrix')
    data = pd.DataFrame(result['actions'])
    matrix = pd.read_csv(folder/'initial_misses.csv.gz',index_col=[0,1,2])[data.action]
    if matrix.isna().any().any() or len(matrix) != result['initially_missed']:
        raise ValueError('Incomplete source matrix')
    labels = [a[3:].replace('_',',') if a.startswith('ch_') else
              {'spatial':'WPE/cACGMM','adapted':'5-epoch KD'}[a] for a in data.action]
    rows = np.arange(len(labels))
    fig, (heat, count) = plt.subplots(1,2,figsize=(7.1,4),sharey=True,
        gridspec_kw={'width_ratios':[1.65,1]},layout='constrained')
    colors = ['#e4e9e9','#166878']
    if len(matrix):
        heat.pcolormesh(np.arange(len(matrix)+1)+.5,np.arange(len(rows)+1)-.5,
                        matrix.T.to_numpy(dtype=float),shading='flat',edgecolors='face',
                        linewidth=0,antialiased=False,cmap=ListedColormap(colors),vmin=0,vmax=1)
        heat.set_ylim(len(rows)-.5,-.5)
        cumulative=matrix.groupby(level=['session','recording'],sort=False).size().cumsum().tolist()
        for x in cumulative[:-1]:
            heat.axvline(x+.5,color='#7b7772',lw=.7,ls='--')
    heat.set(yticks=rows,yticklabels=labels,ylabel='Microphone subset or action',xlabel='Initially missed turn/device index',
             title='Fixed-identity activity recovery')
    heat.legend(handles=[Patch(color=colors[1],label='Recovered'),Patch(color=colors[0],label='Still below 50%')],
                loc='upper left',bbox_to_anchor=(-.02,-.17),ncol=2,frameon=False,fontsize=7)
    count.axvline(0,color='#7a8080',lw=.7)
    count.hlines(rows,-data.damaged,data.recovered,color='#a8b0b0',lw=1)
    count.scatter(-data.damaged,rows,s=18,color='#a54d32',marker='x',label='Damaged',zorder=3)
    count.scatter(data.recovered,rows,s=17,facecolor='none',edgecolor=colors[1],label='Recovered',zorder=3)
    count.set(xlabel='Turn/device instances',title='Losses and gains')
    count.grid(axis='x',alpha=.2)
    count.legend(loc='upper left',bbox_to_anchor=(-.04,-.17),frameon=False,fontsize=7,ncol=2)
    name='notsofar_native_action_matrix_'+cohort.replace('/','_')
    cap=(f"Paired activity recovery over {result['initially_missed']} initially missed utterance/device instances "
         f"from {result['meetings']} NOTSOFAR meeting(s). Each heatmap column is a reference turn on one device, "
         "sorted by meeting, device and utterance ID. Vertical rules separate devices. All actions share the "
         "initial speaker assignment. The right panel counts losses among previously covered turns to the left "
         "of zero and recoveries to the right. A miss covers less than 5% of a reference turn and a recovery "
         "covers at least 50%. Unchanged Whisper words are aligned separately in the associated per-turn tables.")
    save(fig,name,cap,data)
    receipt(folder/'figure.json',dict(figure=name,summary_sha256=digest(folder/'summary.json'),
            table_sha256=digest(Path('results/tables')/(name+'.csv')),matrix_sha256=result['matrix_sha256']))


if __name__ == '__main__':
    main()
