"""Audit pseudo-label source quality and the actual training duration of each four-hour render."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save as figure
from scripts.serial_experiments import save


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=['dev/scores','test/scores_first_pair','test/scores'])
    cohort=parser.parse_args().cohort
    out=Path('results/metrics/notsofar_device_adaptation')/cohort
    src=json.loads((out/'synthesis.json').read_text());rows=[]
    for r in src['rows']:
        path=out.parent/r['session']/r['device']/'synthesis'
        if digest(path/'complete.json')!=src['receipts'][r['session']+'/'+r['device']]:raise ValueError('Different source')
        with gzip.open(path/'rendered.jsonl.gz','rt') as f:actual=[json.loads(line) for line in f]
        if len(actual)!=r['mixtures'] or sum(x['samples'] for x in actual)/16000!=r['rendered_seconds']:
            raise ValueError('Incomplete waveform ledger')
        hours=r['rendered_seconds']/3600
        counts=r['pool_reference_seconds'];duration=sum(counts.values())
        rows.append(dict(session=r['session'],device=r['device'],pseudo_speakers=len(r['represented_speakers']),
                         rendered_hours=hours,eligible_hours=r['eligible_seconds']/3600,windows=r['eligible_windows'],
                         eligible_fraction=r['eligible_seconds']/r['rendered_seconds'] if hours else None,
                         selected_source_seconds=duration,correct_solo_seconds=counts['correct_solo'],
                         correct_solo_fraction=counts['correct_solo']/duration if duration else None,
                         clipped_mixtures=r['pcm16_out_of_range'],mixtures=r['mixtures']))
    df=pd.DataFrame(rows);tag='notsofar_pseudolabel_support_'+cohort.replace('/','_')
    fig,axes=plt.subplots(1,2,figsize=(6.15,2.65),sharex=True,layout='constrained')
    for ax,stat,label in zip(axes,['eligible_fraction','correct_solo_fraction'],['Rendered time in trainable\nmixtures (%)','Selected source time with only\nthe assigned speaker (%)']):
        for count,group in df.groupby('pseudo_speakers'):
            values=100*group[stat].dropna().to_numpy()
            # Horizontal offsets distinguish physical devices with the same estimated roster size.
            ax.scatter(count+np.linspace(-.09,.09,len(values)) if len(values)>1 else np.full(len(values),count),
                       values,s=20,c='#28748a',alpha=.75)
        ax.set(ylim=(-3,103),xlabel='Estimated source identities',ylabel=label,
               xticks=sorted(set(df.pseudo_speakers)))
        ax.grid(axis='y',alpha=.2)
    figure(fig,tag,f"Adaptation supervision from {len(rows)} physical NOTSOFAR devices in {src['meetings']} meeting(s). Each point represents one device recording. Left, the share of rendered time in whole mixtures with a complete native eight-second training window and a representable reference channel. Short mixtures remain in the duration denominator. Right, the share of time in the sampled source intervals that was actually exclusive speech from the assigned identity, scored after generation. Both depend on this reconstruction's fragment sampling and overlap schedule.",df)
    save(out/'support.json',dict(rows=rows,figure=tag,source_sha256=digest(out/'synthesis.json'),table_sha256=digest(Path('results/tables')/(tag+'.csv'))))


if __name__=='__main__':main()
