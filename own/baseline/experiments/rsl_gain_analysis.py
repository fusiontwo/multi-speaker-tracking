"""Matched localization transitions on original RSL test audio under common-gain scaling."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save
from experiments.rsl_test_localization import inventory

M=Path('results/metrics/phasecoder_rsl_test')


def angles(bins,truth):
    degrees=-180+10*bins
    errors=abs((degrees-truth+180)%360-180).astype(float)
    errors[bins==37]=np.nan
    return errors


def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--whole',action='store_true')
    group.add_argument('--pre-reset',action='store_true')
    args=parser.parse_args()
    if args.whole and not (M/'whole_test_directory.json').is_file():
        raise ValueError('Native full release scoring must finish first')
    roster=json.loads(Path('configs/rsl_pre_reset_recordings.json').read_text())['recordings'] if args.pre_reset else inventory()
    if args.pre_reset and len(roster)!=36:raise ValueError('Unexpected saved recording roster')
    if not (args.whole or args.pre_reset):
        if len(roster)<12:raise ValueError('First twelve archive members required')
        roster=roster[:12]
    label='whole' if args.whole else ('pre_reset36' if args.pre_reset else 'first12')
    out=M/('gain_'+label);out.mkdir(exist_ok=True)
    rows=[]
    protocol=digest(M/'protocol.json')
    receipts={}
    for member in roster:
        name=Path(member['path']).stem
        folder=M/name;receipt=folder/'complete.json';r=json.loads(receipt.read_text())
        if r['input_sha256']!=member['sha256'] or r['protocol_sha256']!=protocol:
            raise ValueError('Changed original recording or evaluation conditions')
        receipts[name]=digest(receipt)
        results={}
        for profile in r['outputs']:
            key=profile['mode'];file=folder/(key+'.npz')
            if digest(file)!=profile['sha256']:raise ValueError('Native model output changed')
            with np.load(file) as a:
                results[key]=(angles(a['azimuth'].argmax(1),r['azimuth_deg']),a['vad_fraction']>=.5)
        raw,active=results['raw'];norm,vad=results['common_peak']
        if not np.array_equal(active,vad) or len(raw)!=len(norm):raise ValueError('Unmatched frame clocks')
        for i in np.flatnonzero(active):
            rows.append(dict(recording=name,frame=int(i),azimuth_deg=r['azimuth_deg'],distance_m=r['distance_m'],
                raw_error_deg=raw[i],scaled_error_deg=norm[i],raw_correct=bool(raw[i]<=10),scaled_correct=bool(norm[i]<=10),
                raw_abstention=bool(np.isnan(raw[i])),scaled_abstention=bool(np.isnan(norm[i]))))
    f=pd.DataFrame(rows)
    f['gained']=~f.raw_correct & f.scaled_correct;f['lost']=f.raw_correct & ~f.scaled_correct
    f['frames']=1
    metrics=['frames','gained','lost','raw_correct','scaled_correct','raw_abstention','scaled_abstention']
    g=f.groupby('recording')[metrics].sum().reindex([Path(x['path']).stem for x in roster])
    if g.isna().any().any():raise ValueError('Empty active-frame recording')
    rng=np.random.default_rng(2026)
    boot=g.to_numpy()[rng.integers(0,len(g),(4000,len(g)))].sum(1)
    diffs=(boot[:,1]-boot[:,2])/boot[:,0]
    vals={k:int(f[k].sum()) for k in metrics}
    framefile=out/'paired_frames.csv.gz';f.to_csv(framefile,index=False,compression='gzip')
    figure='rsl_test_gain_transitions_'+label
    table=Path('results/tables')/(figure+'.csv');g.reset_index().to_csv(table,index=False)
    d=dict(recordings=len(g),**vals,delta_accuracy=(vals['gained']-vals['lost'])/vals['frames'],
        paired_recording_bootstrap_CI95=np.quantile(diffs,[.025,.975]).tolist(),active_frame_csv_sha256=digest(framefile),
        by_recording_csv_sha256=digest(table),source_sha256=receipts,protocol_sha256=protocol,code_sha256=digest(__file__),
        scope='Archive order, without outcome selection. The same non-overlapping 250 ms frames use a fixed raw-mic VAD. Positive and negative transitions use signed bins and count model abstention as incorrect. Descriptive uncertainty resamples recordings. Adjacent frames and repeated talkers/positions can be correlated. The complete directory requires a separate archive-integrity receipt. Prefix results use acquisition order.')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.4,3.05),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
    for _,r in g.iterrows():
        ax.plot([0,1],100*r[['raw_correct','scaled_correct']].to_numpy(dtype=float)/r.frames,
                color='#7e99a5',alpha=.51,lw=.9,marker='o',ms=2.4)
    ax.plot([0,1],np.array([vals['raw_correct'],vals['scaled_correct']])*100/vals['frames'],
            color='#183c53',lw=2.4,marker='o',ms=4,label='Pooled frames')
    ax.set(xticks=[0,1],xticklabels=['Original level','Common gain'],xlim=(-.20,1.2),ylim=(-2,102),ylabel='Azimuth accuracy within 10° (%)')
    ax.grid(axis='y',alpha=.2);ax.legend(loc='lower left',fontsize=7,frameon=False)
    counts=np.array([vals['gained'],vals['lost']])
    bars=bx.bar([0,1],100*counts/vals['frames'],width=.58,color=['#367e78','#a75652'])
    bx.bar_label(bars,labels=[f'{n:,}' for n in counts],padding=3,fontsize=8)
    bx.set(xticks=[0,1],xticklabels=['Newly correct','Newly incorrect'],ylabel='Share of active frames (%)',ylim=(0,max(4,125*max(counts)/vals['frames'])))
    bx.grid(axis='y',alpha=.2);bx.set_axisbelow(True)
    save(fig,figure,f'Effect of a common waveform gain on the original PhaseCoder azimuth predictions over {len(g)} RSL test recordings. Each line follows one recording on identical active 250 ms frames. The thick line pools frames. Bars report matched changes in correctness, with absolute counts above each bar. Abstentions count as errors. The signed-bin decoder and activity detector are qualified local choices.',g.reset_index())
    if args.pre_reset:
        d['frozen_roster_sha256']=digest('configs/rsl_pre_reset_recordings.json')
        d['first12_vs_next24']=[dict(recordings=len(part),**{col:int(part[col].sum()) for col in metrics}) for part in (g.iloc[:12],g.iloc[12:])]
    (out/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps({k:v for k,v in d.items() if k not in ('source_sha256','scope')},indent=2))


if __name__=='__main__':main()
