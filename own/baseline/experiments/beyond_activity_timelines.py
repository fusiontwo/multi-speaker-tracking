"""Case review of native waveforms and speaker-aligned predictions for both activity thresholds."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluation.io import digest, load_audio, read_jsonl
from scripts.serial_experiments import save

QUAL = Path('results/metrics/baseline_qualification/beyond_der')
OUT = Path('results/figures/beyond_activity_review')
PALETTE = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#695094','#69513C']


def clip(rows, mapping, start, end):
    spans = []
    for row in rows:
        a,b=max(start,row['start']),min(end,row['end'])
        if a<b:
            label=mapping.get(row['speaker'],'unmatched')
            spans.append((label,a,b))
    return spans


def csv_file(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((QUAL/'protocol.json').read_text())
    archived=Path('results/metrics/beyond_der_local/baseline/notsofar')
    old={r['session']:r for r in read_jsonl(archived/'predictions.jsonl')}
    scores={r['session']:r for r in read_jsonl(archived/'metrics.jsonl')}
    meetings={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']=='test'}
    if set(protocol['test'])!=set(meetings):
        raise ValueError('Different test cohort')
    key=lambda sid: sha256(('activity-case-2026/'+sid).encode()).digest()
    selected=sorted(meetings,key=key)[:24]
    cuts=[];intervals=[];envelopes=[];files={}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6})
    for group in range(6):
        fig,axs=plt.subplots(2,2,figsize=(8.0,5.35),layout='constrained')
        for ax,sid in zip(axs.flat,selected[group*4:group*4+4],strict=True):
            s=meetings[sid]; rec=next(r for r in s['recordings'] if r['recording']==old[sid]['recording'])
            rate=rec['sample_rate']
            position=sha256(('activity-position-2026/'+sid).encode()).digest()
            j=int.from_bytes(position[:8],'big')/(2**64-1)
            start=round((.15+.70*j)*(rec['duration']-12)*rate)/rate;end=start+12
            wave,sr=load_audio(rec,start,end,channels=[0])
            if sr!=rate or len(wave)!=12*rate:
                raise ValueError('Waveform clock mismatch')
            wave=wave[:,0];bins=np.array_split(wave,480)
            low=np.array([float(x.min()) for x in bins]);high=np.array([float(x.max()) for x in bins])
            t=start+(np.arange(len(bins))+.5)*12/len(bins)
            for tm,l,h in zip(t,low,high):
                envelopes.append(dict(session=sid,time_s=tm,min_amplitude=l,max_amplitude=h))
            peak=max(np.max(np.abs(low)),np.max(np.abs(high)),1e-8)
            ax.fill_between(t,3.55+.35*low/peak,3.55+.35*high/peak,color='#394D5E',lw=.4)
            ref_ids=sorted({u['speaker'] for u in s['utterances']})
            index={label:i for i,label in enumerate(ref_ids+['unmatched'])}
            local=json.loads((QUAL/'test'/sid/'prediction.json').read_text())
            tracks=[('reference',s['utterances'],{k:k for k in ref_ids}),
                    ('activity_050',old[sid]['segments'],scores[sid]['mapping']),
                    ('activity_dev',local['segments'],local['mapping'])]
            counts={}
            for level,(name,rows,mapping) in zip((2,1,0),tracks,strict=True):
                spans=clip(rows,mapping,start,end)
                counts[name]=len(spans)
                for who,a,b in spans:
                    intervals.append(dict(session=sid,track=name,speaker=who,start_s=a,end_s=b))
                    color='#777777' if who=='unmatched' else PALETTE[index[who]%len(PALETTE)]
                    dy=.70/len(index);ax.broken_barh([(a,b-a)],(level+.06+index[who]*dy,.95*dy),facecolors=color)
                ax.axhline(level-.04,color='#D6DDE1',lw=.45)
            ticks=[start,start+4,start+8,end]
            ax.set(xlim=(start,end),ylim=(-.1,4.15),xticks=ticks,xticklabels=[f'{v:.1f}' for v in ticks],
                   yticks=[.4,1.4,2.4,3.55],yticklabels=['Dev 0.25','Default 0.50','Reference','Mic 0'],
                   xlabel='Recording time (s)')
            ax.set_title(sid+'  ·  '+rec['recording'].replace('mc_',''),loc='left',fontweight='bold',fontsize=9)
            ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
            cuts.append(dict(session=sid,recording=rec['recording'],start_s=start,end_s=end,channels=rec['channels'],
                sample_rate_hz=sr,absolute_wave_peak=peak,reference_speakers='|'.join(ref_ids),**counts))
        name=f'activity_cases_{group+1:02}'
        fig.suptitle('NOTSOFAR speaker activity on the native recording clock',fontsize=11,fontweight='bold')
        for ext in ('pdf','svg','png'):
            path=OUT/(name+'.'+ext);fig.savefig(path,dpi=350 if ext=='png' else None);files[path.name]=digest(path)
        plt.close(fig)
        (OUT/(name+'.caption.txt')).write_text(
            'Each panel shows a twelve-second excerpt from a different NOTSOFAR test meeting. The upper trace is the peak-normalized microphone-zero amplitude envelope. Colored lanes identify reference speakers within each meeting. Gray marks an unmatched output. Both prediction tracks use whole-meeting optimal speaker matching and the same trained weights and counting threshold. Only the activity threshold changes. Windows were selected by a fixed hash of the recording identifier before drawing the traces. All horizontal axes use recording time in seconds.\n')
    for name,rows in [('windows',cuts),('intervals',intervals),('waveform_envelopes',envelopes)]:
        path=OUT/(name+'.csv');csv_file(path,rows);files[path.name]=digest(path)
    save(OUT/'index.json',dict(selection='First 24 SHA-256 sorted independent test meeting IDs, salt activity-case-2026/, independent activity-position-2026/ hash for 12-s windows within the central 70% of possible starts.',panels=len(cuts),
        sessions_with_reference_activity=sum(bool(c['reference']) for c in cuts),
        windows_with_no_default_activity=sum(not c['activity_050'] for c in cuts),
        windows_with_no_dev_activity=sum(not c['activity_dev'] for c in cuts),code=digest(__file__),counts_sha256=digest(QUAL/'summary.json'),files=files))


if __name__=='__main__':
    main()
