"""Measured-only research figures. PDF/SVG vectors and 600 dpi PNG + CSV + caption."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
