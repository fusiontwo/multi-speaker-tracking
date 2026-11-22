"""Plot paired native-source spatial changes and the corresponding register for the original crop study."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl
from experiments.figures import plt,save

ROOT=Path('results/metrics/mca_original_simulation/spatial_oracle')


def main():
    s=json.loads((ROOT/'summary.json').read_text())
    if digest(ROOT/'source_actions.jsonl')!=s['table_sha256']:raise ValueError('Source measurements changed')
    t=pd.DataFrame(read_jsonl(ROOT/'source_actions.jsonl'))
    d=t[t.coverage & t.reference.eq(0)].copy()
    d['microphones']=d.channels.map(len)
    if d.groupby(['mask','microphones']).size().ne(14).any():raise ValueError('Paired coverage mismatch')
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.65),layout='constrained',gridspec_kw={'width_ratios':[1.12,1]})
    a,b=axes
    for mask,color,label,offset in [('learned','#37597b','Six-update MC',-.07),('oracle','#b06b38','Oracle mask',.07)]:
        v=d[d['mask']==mask]
        for i,n in enumerate([2,4,7]):
            g=v[v.microphones==n]
            means=g.groupby('source').gain.mean().to_numpy()
            a.scatter(i+offset+np.array([-.025,0,.025]),means,facecolor='white',edgecolor=color,s=18,lw=.8,zorder=3)
        avg=v.groupby('microphones').gain.mean().reindex([2,4,7])
        a.plot(np.arange(3)+offset,avg,marker='D',ms=4,color=color,lw=1.2,label=label,zorder=4)
        order=v.pivot(index=['source','start','slot'],columns='microphones',values='gain')
        diff=np.sort((order[7]-order[2]).values)
        b.step(diff,np.arange(1,len(diff)+1)/len(diff),where='post',color=color,lw=1.3)
        b.scatter(diff,np.arange(1,len(diff)+1)/len(diff),s=9,facecolor=color,edgecolor='none')
    a.axhline(0,color='#808080',lw=.7,ls='--');b.axvline(0,color='#808080',lw=.7,ls='--')
    a.set_xticks([0,1,2],['2','4','7']);a.set_xlabel('Microphones in beamformer')
    a.set_ylabel('Mean SI-SDR gain (dB)');a.legend(fontsize=7,frameon=False,loc='upper left')
    b.set_xlabel('Full array minus two microphones (dB)');b.set_ylabel('Fraction of target slots')
    b.set_yticks([0,.25,.5,.75,1]);b.set_ylim(-.025,1.05)
    a.grid(axis='y',alpha=.2);b.grid(axis='y',alpha=.2)
    save(fig,'mca_original_sim_spatial_masks','Effect of beamformer channel count with the time-frequency masks held fixed on six three-second validation crops from three original NOTSOFAR simulation scenes. Filled diamonds show means over the same 14 active target slots and open circles show scene means. The right panel gives the empirical distribution of each slot’s full-array minus two-microphone SI-SDR. The learned separation component received six updates and reference activity. Oracle masks use the original source images. The small number of scenes limits population inference.',d.drop(columns='channels'))


if __name__=='__main__':main()
