"""Render the current, explicitly labeled historical and repeat comparisons."""
from study import HERE

def write_report(doc,filename):
    score=doc['score']
    complete=all(side+'-repeat' in score for side in ('A','B'))
    lines=['# Clean-input Nemotron repeatability on AMI SDM at 0.32 s','',
        ('Both fresh repeats have been scored.' if complete else
         f"{sum(n.endswith('-repeat') for n in score)} of 2 fresh repeats have been scored in this report."),
        'The original jobs each logged seed 42. These repeats use the same initialization, original manifests, BF16 and the unmodified 3,000-second feature budget. The input receipt checks the WAV bytes and decoded PCM against the AMI provider for all 16 recordings. [Registration and command history](registration.json) · [Queue status](status.json)','',
        '| Observation | DER % | SCA % | Count MAE |',
        '|---|---:|---:|---:|']
    for name,s in score.items():
        lines.append(f"| {name} | {s['DER_percent']:.6f} | {s['SCA_percent']:.2f} | {s['speaker_count_MAE']:.3f} |")
    lines+=['','| Left minus right | Identical RTTMs / 16 | Identical posteriors / 16 | Corpus DER difference, pp | TS3003c contribution, pp |',
            '|---|---:|---:|---:|---:|']
    for name,p in doc['comparisons'].items():
        d=p['per_recording']['TS3003c']
        lines.append(f"| {name} | {p['identical_rttms']} | {p['identical_posteriors']} | {p['delta_DER_pp']:+.6f} | {d['contribution_pp']:+.6f} |")
    lines+=['','## TS3003c','']
    for name,p in doc['comparisons'].items():
        d=p['per_recording']['TS3003c'];b=p['TS3003c_top_error_bins'][0]
        line=f"{name} yielded {d['error_s']:+.3f} error speaker-seconds on TS3003c, including {d['miss_s']:+.3f} missed, {d['confusion_s']:+.3f} confused and {d['false_alarm_s']:+.3f} false-alarm speaker-seconds."
        if abs(b['delta_error_s'])>1e-8:
            line+=f" The largest absolute one-minute difference was {b['delta_error_s']:+.3f} s in [{b['start_s']}, {b['end_s']}) s."
        lines += [line,'']
    if complete:
        pairs=[doc['comparisons'][k+'-repeat minus '+k] for k in ('A','B')]
        if all(p['identical_rttms']==p['identical_posteriors']==16 for p in pairs):
            lines+=['The independent execution reproduced every stored RTTM and posterior on its own stack. The between-stack difference persisted on the same clean input. Each stack has two observations at seed 42.','']
        else:
            for side,p in zip(('A','B'),pairs):
                affected=[uid for uid,v in p['per_recording'].items() if not(v['identical_rttm'] and v['identical_posterior'])]
                lines += [f"Within-stack changes on {side} affected {', '.join(affected) or 'zero recordings'}.",'']
    lines+=[f"[Per-recording metrics and hashes]({filename}-recordings.csv) · [Component and timing comparisons]({filename}.json)",'']
    tmp=HERE/'REPORT.md.pending'
    tmp.write_text('\n'.join(lines));tmp.replace(HERE/'REPORT.md')
