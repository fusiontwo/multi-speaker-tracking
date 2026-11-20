import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.models import Models
from motivation.metrics import errors
sources=json.loads((B/'data/sources/manifest.json').read_text());data=np.load(R/'data/nominal_angular_audio.npz');m=Models(diarize=False);out=R/'results/spatial_asr';out.mkdir(exist_ok=True);rows=[]
for key in data.files:
 pair,angle,method=key.split('_',2);p=out/f'{key}.json'
 if p.exists():q=json.loads(p.read_text())
 else:
  rec=m.transcribe(data[key]);q=dict(pair=int(pair),angle_deg=int(angle),method=method,asr=rec,**errors(sources[2*int(pair)]['text'],rec['text']));p.write_text(json.dumps(q,indent=2))
 rows.append({k:v for k,v in q.items() if k!='asr'})
df=pd.DataFrame(rows);df.to_csv(R/'results/nominal_spatial_asr.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4))
for method,g in df.groupby('method'):
 points=g.groupby('angle_deg').apply(lambda z:(z.substitutions+z.deletions+z.insertions).sum()/z.n_words.sum(),include_groups=False);ax.plot(points,'o-',label=method)
ax.set(xlabel='Nominal source angular separation (degrees)',ylabel='Target-reference WER (interferer words count as errors)',title='Level A ideal direct-path simulation, 5 source pairs x 5 angles\nWhisper large-v3-turbo; known target; no room model');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(R/'plots/nominal_angle_vs_asr.png',dpi=160)
