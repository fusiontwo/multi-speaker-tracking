import numpy as np
import pandas as pd
from .common import ROOT,dump

def main():
    u=pd.read_csv(ROOT/'results/utterances.csv');rng=np.random.default_rng(617);rows=[]
    for speaker,g in u.groupby('speaker'):
        groups=g.scene.unique();vals=[];miss=[]
        if len(groups)>=2:
            for _ in range(2000):
                z=pd.concat([g[g.scene==s] for s in rng.choice(groups,len(groups),replace=True)])
                vals.append(float(np.average(z.baseline_wer,weights=z.n_words)));miss.append(float(z.baseline_empty.mean()))
        rows.append(dict(speaker=speaker,scenes=len(groups),utterances=len(g),words=int(g.n_words.sum()),
            diagnostic_wer=float(np.average(g.baseline_wer,weights=g.n_words)),empty_rate=float(g.baseline_empty.mean()),
            wer_ci_low=np.quantile(vals,.025) if vals else None,wer_ci_high=np.quantile(vals,.975) if vals else None,
            empty_ci_low=np.quantile(miss,.025) if miss else None,empty_ci_high=np.quantile(miss,.975) if miss else None,
            ci_status='scene bootstrap conditional on observed meetings; small clusters' if vals else 'not estimable: one scene'))
    pd.DataFrame(rows).to_csv(ROOT/'results/speaker_reliability.csv',index=False)
    dump(ROOT/'results/reliability_notes.json',dict(metric='diagnostic temporally matched utterance WER, not global cpWER',
        repetitions=2000,seed=617,warning='Repeated speaker/room effects not identifiable with current sampling. Missing intervals mean insufficient independent scenes.'))

if __name__=='__main__':main()
