"""Score all official challenge devices as soon as SC and NSD inference finishes."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.intervals import by_speaker, duration, intersect
from evaluation.io import digest
from experiments.figures import plt, save as figure
from scripts.serial_experiments import save


SRC=Path('results/metrics/notsofar_challenge_sc_nsd/test')
OUT=Path('results/failure_analysis/notsofar_initializer_full')
SC, NSD='spectral_clustering','SC_initialized_NSD'
COMPONENTS=['miss_seconds','false_alarm_seconds','confusion_seconds']


def grade_device(key,sha):
    metrics=[];turns=[]
    folder=SRC/key
    p=folder/'complete.json'
    if digest(p)!=sha:raise ValueError('Changed device receipt')
    rec=json.loads(p.read_text())
    for name in ['per_turn.jsonl.gz','metrics.json','profiles.json','sc_metadata.json','frontend_metadata.json']:
        if digest(folder/name)!=rec['files'][name]:raise ValueError('Changed native diagnostic')
    scores=json.loads((folder/'metrics.json').read_text())
    profile=json.loads((folder/'profiles.json').read_text())
    sc_time=json.loads((folder/'sc_metadata.json').read_text())['seconds']
    for action in (SC,NSD):
        d=scores[action]
        if d['max_abs_nist_error_s']>.005001 or any(abs(d[q]-d['nist'][q])>.005001 for q in COMPONENTS):
            raise ValueError('NIST score differs from saved interval metrics')
        metrics.append(dict(key=key,session=rec['session'],device=rec['recording'],action=action,**{k:d[k] for k in COMPONENTS},
            reference_s=d['reference_speaker_seconds'],JER=d['JER'],count_error=d['count_absolute_error'],
            source_s=rec['source_seconds'],runtime_s=sc_time if action==SC else rec['seconds']))
    hyp=by_speaker(profile[NSD],scores[SC]['scored_uem'])
    initial_map=scores[SC]['mapping']
    by_ref={ref:hyp.get(slot,[]) for slot,ref in initial_map.items()}
    if set(hyp)-set(json.loads((folder/'frontend_metadata.json').read_text())['speakers']):
        raise ValueError('New track lacks native enrollment ID')
    with gzip.open(folder/'per_turn.jsonl.gz','rt') as f:
        rows=[r for r in map(json.loads,f) if r['prediction_status']=='scored']
    ref={r['utterance_id']:r for r in rows if r['baseline_prediction']==SC}
    posterior={r['utterance_id']:r for r in rows if r['baseline_prediction']==NSD}
    if set(ref)!=set(posterior):raise ValueError('Mismatched reference turns')
    for uid,r in ref.items():
        iv=intersect([[r['start'],r['end']]],scores[SC]['scored_uem'])
        after=duration(intersect(iv,by_ref.get(r['ground_truth_speaker'],[])))/duration(iv)
        before=r['mapped_activity_recall']
        turns.append(dict(session=r['session'],recording=r['recording'],utterance_id=uid,
            speaker=r['ground_truth_speaker'],start=r['start'],end=r['end'],speaker_duration=r['speaker_total_speaking_duration'],
            overlap_ratio=r['overlap_ratio'],before=before,after_fixed_id=after,after_rematched=posterior[uid]['mapped_activity_recall'],
            first_miss=before<.05,first_covered=before>=.5,recovered=before<.05 and after>=.5,damaged=before>=.5 and after<.5))
    return metrics,turns


def main():
    roster=SRC/'completion.json'
    files=json.loads(roster.read_text())['receipts']
    official=json.loads(Path('results/metrics/notsofar_challenge_devices/roster_complete.json').read_text())
    if len(files)!=official['recordings'] or official['meetings']!=80:
        raise ValueError('Full 80-meeting challenge inventory required')
    OUT.mkdir(parents=True,exist_ok=True)
    metrics=[];turns=[]
    for key,sha in sorted(files.items()):
        m,t=grade_device(key,sha)
        metrics.extend(m)
        turns.extend(t)
    raw=pd.DataFrame(metrics);ledger=pd.DataFrame(turns)
    if raw.groupby('session').key.nunique().ne(2).any():raise ValueError('Incomplete paired microphone data')
    records=OUT/'per_utterance.csv.gz';ledger.to_csv(records,index=False,compression={'method':'gzip','mtime':0})
    dev=OUT/'device_scores.csv';raw.to_csv(dev,index=False)
    rows=[];contrasts=[]
    for action,g in raw.groupby('action'):
        den=g.reference_s.sum()
        rows.append(dict(action=action,DER=sum(g[k].sum() for k in COMPONENTS)/den,**{k:g[k].sum()/den for k in COMPONENTS},
            mean_device_JER=g.JER.mean(),count_MAE=g.count_error.mean(),stage_RTF=g.runtime_s.sum()/g.source_s.sum()))
    sums={a:g.groupby('session')[[*COMPONENTS,'reference_s']].sum().sort_index() for a,g in raw.groupby('action')}
    if not sums[SC].index.equals(sums[NSD].index) or not np.allclose(
        sums[SC].reference_s, sums[NSD].reference_s, rtol=0, atol=1e-8
    ):
        raise ValueError('Different devices or reference clock')
    den=sums[SC].reference_s.to_numpy()
    diffs=(sums[NSD][COMPONENTS]-sums[SC][COMPONENTS]).to_numpy()
    draw=np.random.default_rng(2026).integers(0,len(den),(4000,len(den)))
    vals=np.column_stack([diffs,diffs.sum(1)])
    for k,name in enumerate([*COMPONENTS,'DER']):
        boot=vals[draw,k].sum(1)/den[draw].sum(1)
        contrasts.append(dict(component=name,delta_pp=100*vals[:,k].sum()/den.sum(),CI95_pp=(100*np.quantile(boot,[.025,.975])).tolist()))
    stats=[]
    for label,g in [('all',ledger),('zero overlap',ledger[ledger.overlap_ratio==0]),('any overlap',ledger[ledger.overlap_ratio>0])]:
        stats.append(dict(scope=label,turn_devices=len(g),reference_turns=g.utterance_id.nunique(),
            initially_missed=int(g.first_miss.sum()),previously_covered=int(g.first_covered.sum()),recovered=int(g.recovered.sum()),damaged=int(g.damaged.sum()),
            rematched_recovered=int((g.first_miss & g.after_rematched.ge(.5)).sum())))
    name='notsofar_initializer_full'
    fig,ax=plt.subplots(figsize=(5.2,2.55),layout='constrained')
    for y,r in enumerate(contrasts):
        mid=r['delta_pp'];lo,hi=r['CI95_pp']
        ax.errorbar(mid,y,xerr=[[max(0,mid-lo)],[max(0,hi-mid)]],fmt='D',capsize=3,ms=5,color='#235e74')
    ax.set_yticks(range(4),['Miss','False alarm','Confusion','Total DER']);ax.invert_yaxis()
    ax.axvline(0,color='#594d4c',lw=.85);ax.grid(axis='x',alpha=.2);ax.set_xlabel('NSD minus spectral clustering (percentage points)')
    figure(fig,name,'Change in diarization errors after the released NSD component refines a spectral-clustering initialization. The same microphone channel is retained in both conditions for each of 160 recordings across 80 official NOTSOFAR challenge meetings. Negative differences indicate fewer errors. Scores include overlap with zero collar. Intervals resample complete meetings 4,000 times, retaining both arrays per meeting. The available NSD weight comes from the single-channel DCF release.',pd.DataFrame(contrasts))
    save(OUT/'summary.json',dict(meetings=len(den),devices=len(files),scores=rows,changes=contrasts,activity=stats,figure=name,
        source_sha256=digest(roster),records_sha256=digest(records),devices_sha256=digest(dev),code_sha256=digest(__file__),
        scope='Reference activity and NIST scoring only. Recovery requires initially below 5% and finally at least 50% coverage; damage crosses downward through 50%. '
              'NSD keeps the spectral cluster enrollment identity. The original target model and author teacher are unavailable. '
              'These two physical devices per meeting share the underlying reference words. Timings use the respective native SC and full SC-to-NSD pipeline logs.'))


if __name__=='__main__':
    main()
