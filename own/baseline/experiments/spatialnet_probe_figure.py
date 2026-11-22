"""Compare original-simulation count readouts and paired target recovery using real outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save

ROOT=Path('results/metrics/spatialnet_original_sim_transfer')


def main():
    s=json.loads((ROOT/'summary.json').read_text())
    if digest(ROOT/'frame_count_probes.jsonl')!=s['frame_table_sha256'] or digest(ROOT/'targets.jsonl')!=s['target_table_sha256']:
        raise ValueError('Native output table mismatch')
    f=pd.DataFrame(read_jsonl(ROOT/'frame_count_probes.jsonl'));f=f[f.split=='val']
    sources=pd.DataFrame(read_jsonl(ROOT/'targets.jsonl'))
    v=sources[sources.active_slots<=2].copy()
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.1,2.85),layout='constrained')
    rows=[]
    modes=[('reference_log_spectrum','Reference\nspectrum'),('initial','Initial\nembedding'),('first_update','One-update\nembedding')]
    for i,(mode,label) in enumerate(modes):
        parts=[]
        for name,t in f.groupby('source'):
            hit=int(t[mode].eq(t.concurrent).sum())
            parts.append(100*hit/len(t))
            rows.append(dict(panel='count probe',method=mode,source=name,correct_frames=hit,eligible_frames=len(t)))
        ax.scatter(i+np.linspace(-.08,.08,len(parts)),parts,s=18,color='#879ba4',linewidths=0)
        z=s['probes'][mode];pc=100*z['correct']/z['frames']
        ax.scatter(i,pc,marker='_',s=290,linewidths=2.0,color='#153e56',zorder=3)
    ax.set_xticks(range(3),[m[1] for m in modes],fontsize=7)
    ax.set(ylabel='Correct active-speaker count (%)',ylim=(0,100),xlim=(-.4,2.4))
    ax.scatter([],[],color='#879ba4',s=15,label='Scene');ax.scatter([],[],marker='_',s=80,color='#153e56',label='Pooled')
    ax.legend(ncol=2,loc='upper right',frameon=False,fontsize=7)
    for r in v.itertuples():
        a=r.spatialnet_SI_SDR_dB-r.reference_SI_SDR_dB;b=r.MCA_identified_SI_SDR_dB-r.reference_SI_SDR_dB
        bx.plot([0,1],[a,b],lw=.75,color='#a6afb0',zorder=1)
        bx.scatter([0,1],[a,b],s=17,color=['#3a7489','#9a624e'],zorder=2)
        for tag,gain in [('SpatialNet first update',a),('MCA six updates',b)]:
            rows.append(dict(panel='same target',method=tag,source=r.source,crop=r.crop,slot=r.slot,SI_SDR_gain_dB=gain))
    bx.axhline(0,lw=.9,ls='--',c='#384c54')
    bx.set_xticks([0,1],['Blind SpatialNet\none update','Activity-conditioned MCA\nsix updates'],fontsize=7)
    bx.set(ylabel='Target SI-SDR gain (dB)',xlim=(-.4,1.4))
    for panel in [ax,bx]:panel.grid(axis='y',alpha=.20);panel.set_axisbelow(True)
    save(fig,'spatialnet_simulation_representation','Left, simultaneous-speaker count from a frozen linear probe fit on three training scenes and scored on three held-out scenes of the original NOTSOFAR simulation. The input is reference-microphone log magnitude or the frequency-averaged final SpatialNet representation. Points represent individual scenes and horizontal marks pool frames. Right, each line compares the same target with two or fewer active sources on the crop. Blind SpatialNet receives oracle output assignment. MCA receives oracle activity. These partially trained models cannot establish a ranking of converged systems.',pd.DataFrame(rows))


if __name__=='__main__':main()
