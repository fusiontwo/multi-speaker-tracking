"""Render the fixed-identity source comparison from the frozen synthetic four-speaker run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.io import digest
from scripts.serial_experiments import save

BASE=Path('results/metrics/baseline_qualification/mca_acceptance/identity_stitched')
OUT=Path('results/figures/mca_repair')


def main():
    fig,axes=plt.subplots(1,2,figsize=(7,3.55),layout='constrained',sharey=True)
    fields=[]
    for ax,mode,title in zip(axes,('before','transfer'),('Before repair','After repair'),strict=True):
        source=BASE/mode/'sources.csv'
        receipt=json.loads((source.parent/'summary.json').read_text())
        if digest(source)!=receipt['table']:raise ValueError('Changed source measurements')
        rows=pd.read_csv(source).query('count == 4').sort_values('slot')
        matrix=np.array([json.loads(v) for v in rows.pairwise_scores])
        im=ax.imshow(matrix,cmap='cividis',vmin=-50,vmax=15,aspect='equal')
        for i,j in np.ndindex(matrix.shape):
            color='white' if matrix[i,j]<-17 else '#18242a'
            ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=9,color=color)
            fields.append(dict(weights=mode,enrolled_output=i+1,reference_source=j+1,SI_SDR_dB=matrix[i,j]))
        ax.set(title=title,xticks=range(4),xticklabels=range(1,5),yticks=range(4),yticklabels=range(1,5),xlabel='Reference speaker')
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values():spine.set_visible(False)
    axes[0].set_ylabel('Enrolled output')
    bar=fig.colorbar(im,ax=axes,location='bottom',shrink=.73,aspect=30,pad=.07,extend='min')
    bar.set_label('SI-SDR (dB)')
    OUT.mkdir(parents=True,exist_ok=True)
    stem=OUT/'fixed_identity'
    for ext in ('pdf','svg','png'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=330,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
    pd.DataFrame(fields).to_csv(stem.with_suffix('.csv'),index=False)
    stem.with_suffix('.caption.txt').write_text('Fixed-identity separation on a four-speaker synthetic development mixture. Each cell shows SI-SDR for one estimated output against one known source during the same 4.8 s overlap. The diagonal pairs each enrollment with its target. The native continuous decoder, source waveforms, microphone geometry, noise and sampling interval are identical in both panels. Values below the color scale are printed in full. This is one functional test of the local weights.\n')
    save(OUT/'index.json',dict(program=digest(__file__),inputs={p:digest(BASE/p/'sources.csv') for p in ('before','transfer')},
        outputs={p.name:digest(p) for p in sorted(OUT.glob('fixed_identity.*'))}))


if __name__=='__main__':main()
