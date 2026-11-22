"""Attribute missed reference activity to observable slot availability on both challenge devices."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.mca_dcf_ds.session_nsd import binary_segments
from evaluation.intervals import by_speaker, duration, intersect
from evaluation.io import digest
from experiments.figures import plt, save as save_figure
from experiments.notsofar_initializer_full import OUT as INITIAL, SC, SRC
from scripts.serial_experiments import save


OUT = Path('results/failure_analysis/notsofar_nsd_support')
REASONS = ['Unmapped identity', 'No selected window', 'Under 50% support', 'Sufficient support, missed', 'Recovered']


def read(path):
    return json.loads(path.read_text())


def device_turns(key, sha, turns):
    folder = SRC/key
    if digest(folder/'complete.json') != sha:
        raise ValueError('Changed device receipt')
    receipt = read(folder/'complete.json')
    for src in ['posterior.npz','frontend_metadata.json','metrics.json']:
        if digest(folder/src) != receipt['files'][src]:
            raise ValueError(f'Changed {src} in {key}')
    speaker_ids = read(folder/'frontend_metadata.json')['speakers']
    initial = read(folder/'metrics.json')[SC]
    inverse = {ref: slot for slot, ref in initial['mapping'].items()}
    with np.load(folder/'posterior.npz') as z:
        coverage, posterior = z['coverage'], z['probabilities']
    if np.any((posterior > .5) & (coverage == 0)):
        raise ValueError('Active posterior with no selected enrollment window')
    clock = np.arange(coverage.shape[1]+1)*.01
    uem = initial['scored_uem']
    support = by_speaker(binary_segments(coverage>0,speaker_ids,clock),uem)
    native = by_speaker(binary_segments(posterior>.5,speaker_ids,clock),uem)
    out = []
    for r in turns.itertuples():
        slot = inverse.get(r.speaker)
        intervals = intersect([[r.start,r.end]],uem)
        n = duration(intervals)
        fraction = duration(intersect(intervals,support.get(slot,[]))) / n
        accepted = duration(intersect(intervals,native.get(slot,[]))) / n
        if abs(accepted-r.after_fixed_id)>1e-9 or accepted-fraction>1e-9:
            raise ValueError('Native activity does not reconcile with the parent score')
        # Use the parent value for the recorded threshold decision; CSV roundoff can occur at 0.5.
        if r.first_miss:
            reason = (REASONS[-1] if r.recovered else REASONS[0] if slot is None else
                      REASONS[1] if fraction == 0 else REASONS[2] if fraction < .5 else REASONS[3])
        else:
            reason = None
        out.append(dict(session=r.session,recording=r.recording,utterance_id=r.utterance_id,speaker=r.speaker,
            overlap_ratio=r.overlap_ratio,initial_miss=r.first_miss,assigned=slot is not None,
            selected_coverage=fraction,posterior_coverage=accepted,recovered=r.recovered,reason=reason))
    return out


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parent = INITIAL/'summary.json'
    source = read(parent)
    if digest(INITIAL/'per_utterance.csv.gz') != source['records_sha256'] or digest(SRC/'completion.json') != source['source_sha256']:
        raise ValueError('Changed parent inputs')
    receipts = read(SRC/'completion.json')['receipts']
    turns = pd.read_csv(INITIAL/'per_utterance.csv.gz')
    rows = []
    for (session,device), group in turns.groupby(['session','recording']):
        key = session+'/'+device
        rows.extend(device_turns(key,receipts[key],group))
    df = pd.DataFrame(rows)
    missed = df[df.initial_miss]
    if len(missed) != source['activity'][0]['initially_missed'] or missed.recovered.sum()!=source['activity'][0]['recovered']:
        raise ValueError('Initial misses or recovered count differs from the native ledger')
    groups = [('All',missed),('Without overlap',missed[missed.overlap_ratio==0]),('With overlap',missed[missed.overlap_ratio>0])]
    stats=[]
    for condition, group in groups:
        counts = group.groupby(['session','reason']).size().unstack(fill_value=0).reindex(
            index=sorted(df.session.unique()),columns=REASONS,fill_value=0)
        cells = counts.to_numpy()
        sample = np.random.default_rng(2026).integers(0,len(cells),(4000,len(cells)))
        sampled = cells[sample].sum(1)
        sampled = sampled[sampled.sum(axis=1)>0]
        rates = sampled/sampled.sum(axis=1,keepdims=True)
        for j,reason in enumerate(REASONS):
            lo,hi = np.quantile(rates[:,j],[.025,.975])
            stats.append(dict(condition=condition,reason=reason,turn_devices=int(cells[:,j].sum()),initially_missed=len(group),
                              fraction=cells[:,j].sum()/len(group),low=lo,high=hi))
    fp=OUT/'per_utterance.csv.gz';df.to_csv(fp,index=False,compression={'method':'gzip','mtime':0})
    frame=pd.DataFrame(stats);fig,ax=plt.subplots(figsize=(5.6,3.25),layout='constrained')
    for name,offset,color,mark in [('Without overlap',-.12,'#21667b','o'),('With overlap',.12,'#a45e3c','s')]:
        subset=frame[frame.condition==name]
        x=subset.fraction.to_numpy()*100
        err=np.stack([np.maximum(0,x-100*subset.low),np.maximum(0,100*subset.high-x)])
        ax.errorbar(x,np.arange(len(REASONS))+offset,xerr=err,color=color,fmt=mark,ms=4.5,capsize=2.5,label=name)
    ax.set_yticks(range(len(REASONS)),REASONS);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    ax.set_xlabel('Fraction of initially missed turn/device instances (%)')
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=2,frameon=False,fontsize=8)
    name='notsofar_nsd_enrollment_support'
    save_figure(fig,name,'Disposition of turns missed by spectral clustering before the released single-channel NSD refinement, using the cluster identity mapping fixed on each device. Window support measures the union of original 10 ms frames on which the identity was supplied to the decoder. Each original turn is evaluated on two physical devices. The five outcomes partition initial misses. The confidence intervals resample all devices of each meeting together 4,000 times.',frame)
    save(OUT/'summary.json',dict(meetings=df.session.nunique(),turn_devices=len(df),stats=stats,figure=name,
        records_sha256=digest(fp),parent_sha256=digest(parent),code_sha256=digest(__file__),
        scope='Post-hoc attribution under the fixed spectral-cluster identities and original inference window selections. '
              'Sufficient support is necessary to pass the 50% coverage rule and does not establish that the posterior alone caused the error.'))


if __name__=='__main__':
    main()
