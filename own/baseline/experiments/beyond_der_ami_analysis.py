"""Score full AMI meetings and verify every DER numerator with the independent NIST scorer."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save

OUT=Path('results/metrics/beyond_der_ami')
LABEL={'baseline':'Decoupled','hybrid_alpha1':'Hybrid α=1','hybrid_alpha2':'Hybrid α=2'}


def nist_score(name,pred,reference,uem,work,log=None):
    path=work/'hyp.rttm'
    # Handle genuinely empty outputs with one out-of-UEM sentinel for md-eval's file pairing.
    utterances=pred['segments'] or [dict(start=86400.,end=86400.01,speaker='outside_coverage')]
    path.write_text(''.join(f"SPEAKER {name} 1 {u['start']:.9f} {u['end']-u['start']:.9f} <NA> <NA> {u['speaker']} <NA> <NA>\n" for u in utterances))
    cmd=['perl','vendor/dscore/scorelib/md-eval-22.pl','-af','-r',str(reference),'-s',str(path),'-u',str(uem),'-c','0']
    run=subprocess.run(cmd,check=True,capture_output=True,text=True)
    output=run.stdout
    if log is not None:
        log.write(output+run.stderr)
    return {k:float(re.findall(pattern+r' =\s*([\d.]+)',output)[-1]) for k,pattern in
            [('reference_speaker_seconds','SCORED SPEAKER TIME'),('miss_seconds','MISSED SPEAKER TIME'),
             ('false_alarm_seconds','FALARM SPEAKER TIME'),('confusion_seconds','SPEAKER ERROR TIME')]}


def main():
    p=json.loads((OUT/'protocol.json').read_text())
    c=p['config']
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for name in p['meetings']:
            base=OUT/'references'
            ref=base/f'only_words/rttms/test/{name}.rttm'
            uem=base/f'uems/test/{name}.uem'
            for channel in c['inputs']:
                root=OUT/name/channel
                receipt=json.loads((root/'complete.json').read_text())
                if (receipt['protocol_sha256']!=digest(OUT/'protocol.json') or digest(ref)!=receipt['rttm_sha256']
                        or digest(uem)!=receipt['uem_sha256'] or len(receipt['receipts'])!=3):
                    raise ValueError('AMI score provenance mismatch')
                for r in receipt['receipts']:
                    profile=r['profile']
                    folder=root/profile
                    for key,part in [('turns','turns.jsonl'),('metric','metrics.json'),('prediction','prediction.json')]:
                        if digest(folder/part)!=r[key+'_sha256']:
                            raise ValueError(f'AMI output changed: {folder/part}')
                    pred=json.loads((folder/'prediction.json').read_text())
                    m=json.loads((folder/'metrics.json').read_text())
                    native=nist_score(name,pred,ref,uem,Path(tmp))
                    difference=max(abs(m[k]-v) for k,v in native.items())
                    turns=read_jsonl(folder/'turns.jsonl')
                    if len(turns)!=r['turns'] or difference>.005001:
                        raise ValueError(f'Scorer/coverage disagreement: {folder} {difference}')
                    rows.append(dict(meeting=name,series=name[:-1],profile=profile,channel=channel,
                                     turns=len(turns),missed_turns=sum(i['utterance_level_miss'] for i in turns),
                                     nist_max_abs_seconds=difference,**{k:v for k,v in m.items() if k not in ('profile','mapping','scored_uem')}))
    frame=pd.DataFrame(rows)
    if len(frame)!=96 or frame.duplicated(['meeting','profile','channel']).any():
        raise ValueError('Expected 16 AMI meetings under six distinct conditions')
    frame.to_csv('results/tables/beyond_der_ami_sessions.csv',index=False)
    rng=np.random.default_rng(2026)
    series=sorted(frame.series.unique())
    draws=rng.integers(0,len(series),(2000,len(series)))
    summary=[]
    for (channel,profile),t in frame.groupby(['channel','profile']):
        keys=['miss_seconds','false_alarm_seconds','confusion_seconds','reference_speaker_seconds']
        totals=t[keys].sum().to_numpy()
        bootstrap=t.groupby('series')[keys].sum().loc[series].to_numpy()[draws].sum(1)
        ci=np.quantile(bootstrap[:,:3].sum(1)/bootstrap[:,3],[.025,.975])
        summary.append(dict(channel=channel,profile=profile,meetings=len(t),series=len(series),
            DER=sum(totals[:3])/totals[3],MI=totals[0]/totals[3],FA=totals[1]/totals[3],CF=totals[2]/totals[3],
            DER_low=ci[0],DER_high=ci[1],JER=float(np.average(t.JER,weights=t.reference_count)),
            count_exact=int(t.exact_first_stop.sum()),count_MAE=float(t.first_stop_error.abs().mean()),
            turns=int(t.turns.sum()),turn_misses=int(t.missed_turns.sum()),
            RTF=(t.feature_seconds.sum()+t.inference_seconds.sum())/t.duration.sum(),
            peak_gpu_allocated_bytes=int(t.peak_cuda_allocated_bytes.max())))
    table=pd.DataFrame(summary)
    (OUT/'summary.json').write_text(json.dumps(dict(conditions=summary,scored_inputs=len(frame),meetings=16,
        clusters=series,analysis_sha256=digest(__file__),protocol_sha256=digest(OUT/'protocol.json'),
        scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),nist_max_abs_seconds=float(frame.nist_max_abs_seconds.max()),
        scope='Local frozen EEND-TA checkpoints, no original 80,000h pretraining. Full-session single-channel transfer. Zero collar, overlap included. Count uses the first below-threshold existence stop. The RTF includes shared input features plus one inference; GPU competed with other jobs. Confidence intervals use four meeting series.'),indent=2)+'\n')
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(7.05,2.8),layout='constrained')
    for ax,ch in zip(axes,c['inputs']):
        group=table[table.channel==ch].set_index('profile').loc[c['profiles']]
        x=np.arange(len(group))
        for k,color in [('MI','#879db0'),('FA','#ecb46e'),('CF','#347d91')]:
            prev={'MI':[],'FA':['MI'],'CF':['MI','FA']}[k]
            bottom=group[prev].sum(axis=1).to_numpy() if prev else np.zeros(len(x))
            ax.bar(x,group[k]*100,bottom=bottom*100,color=color,width=.57,label={'MI':'Miss','FA':'False alarm','CF':'Confusion'}[k])
        ax.errorbar(x,group.DER*100,yerr=np.vstack([(group.DER-group.DER_low)*100,(group.DER_high-group.DER)*100]),fmt='none',capsize=3,color='#283846',lw=.8)
        ax.set_xticks(x,[LABEL[i] for i in group.index],fontsize=8)
        ax.set_title({'Array1-01':'Distant microphone','Mix-Headset':'Headset mix'}[ch])
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Diarization error rate (%)')
    axes[1].legend(loc='upper right',frameon=False,fontsize=7)
    save(fig,'beyond_der_ami_microphones','Diarization error components of three locally trained EEND-TA objectives evaluated without adaptation on all 16 AMI test meetings with two original microphone inputs. Bars pool reference speaker time. Intervals resample four meeting series and are descriptive. An error exceeding 100% is possible when the estimated tracks add substantial false-alarm time. Original 80,000-hour pretraining is missing.',table)
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
