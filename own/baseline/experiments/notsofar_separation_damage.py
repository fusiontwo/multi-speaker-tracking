"""Audit unmatched recognizer words against timed references after seven-channel separation."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save as save_figure
from scripts.serial_experiments import save


METRICS = Path('results/metrics')
ROOT = METRICS / 'notsofar_adapted_separation'
OUT = Path('results/failure_analysis/notsofar_separated_words')
COHORTS = ['dev/scores', 'test/scores_first_pair', 'test/scores']


def read(path):
    return json.loads(path.read_text())


def audit_words(turns, mapping, insertions, collar):
    starts = turns.start.to_numpy()
    ends = turns.end.to_numpy()
    names = turns.speaker.to_numpy()
    for w in insertions:
        # Midpoints give a defined location even for native zero-duration words.
        t = (w['start_time'] + w['end_time']) / 2
        identity = mapping.get(w['speaker'])
        active = set(names[(starts - collar <= t) & (t < ends + collar)])
        yield dict(**w, midpoint_s=t, collar_s=collar, mapped_speaker=identity,
                   active_reference_speakers=sorted(active),
                   no_reference_speech=not active, unmapped_identity=identity is None,
                   different_active_speaker_only=bool(active) and identity is not None and identity not in active)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort', choices=COHORTS)
    cohort = parser.parse_args().cohort
    parent = ROOT / cohort / 'summary.json'
    d = read(parent)
    folder = OUT / cohort
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    checked = {}
    with gzip.open(folder / 'words.jsonl.gz', 'wt') as sink:
        for key, sha in sorted(d['receipts'].items()):
            run = ROOT / cohort.split('/')[0] / key
            if digest(run / 'complete.json') != sha:
                raise ValueError('Different recognized recording')
            receipt = read(run / 'complete.json')
            for name in ['turn_word_transitions.csv', 'unmatched_words.jsonl', 'scores.json']:
                if digest(run / name) != receipt['files'][name]:
                    raise ValueError('Native word results changed')
            turns = pd.read_csv(run / 'turn_word_transitions.csv')
            source = METRICS / 'notsofar_challenge_sc_nsd' / cohort.split('/')[0] / key / 'metrics.json'
            checked[str(source)] = digest(source)
            mapping = read(source)['SC_initialized_NSD']['mapping']
            errors = read(run / 'scores.json')
            words = read_jsonl(run / 'unmatched_words.jsonl')
            for collar in [0., .25]:
                evidence = list(audit_words(turns, mapping, words, collar))
                for w in evidence:
                    print(json.dumps(dict(w, recording=key)), file=sink)
                for action in ['raw', 'enhanced']:
                    group = [w for w in evidence if w['action'] == action]
                    if len(group) != errors['fixed_identity_word_insertions'].get(action, 0):
                        raise ValueError('Fixed-identity insertion ledger does not close')
                    rows.append(dict(recording=key, session=key.split('/')[0], device=key.split('/')[1],
                        action=action, collar_s=collar, reference_words=errors['reference_word_timed_tokens'],
                        all_insertions=len(group), no_reference_speech=sum(w['no_reference_speech'] for w in group),
                        different_active_speaker_only=sum(w['different_active_speaker_only'] for w in group),
                        unmapped_identity=sum(w['unmapped_identity'] for w in group),
                        other_stream_same_word=sum(w['other_stream_same_word_overlaps'] for w in group)))
    data = pd.DataFrame(rows)
    if data.empty:
        save(folder / 'summary.json',dict(devices=0,parent_sha256=digest(parent),scope='No scored native streams'))
        return
    name = 'notsofar_separated_word_risk_' + cohort.replace('/', '_')
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.95), layout='constrained', sharey=True)
    keys = [('no_reference_speech','No annotated speech'),('different_active_speaker_only','Other speaker active'),
            ('other_stream_same_word','Same word on\nanother stream')]
    codes = [('raw','#566678','o'), ('enhanced','#a95339','D')]
    zero = data[data.collar_s.eq(0)]
    device_names = sorted(zero.recording.unique())
    if len(device_names) <= 6:
        groups = [(dev, zero[zero.recording.eq(dev)]) for dev in device_names]
        labels = [dev.split('/')[0].replace('MTG_', '') + ' / ' + dev.split('/')[1].split('_')[1].capitalize()
                  for dev in device_names]
    else:
        groups = list(zero.groupby('device', sort=True))
        labels = [dev.replace('mc_', '').replace('_0', '').capitalize() for dev, _ in groups]
    for ax,(metric,title) in zip(axes,keys,strict=True):
        for i,(_, g) in enumerate(groups):
            rates = []
            for action,_,_ in codes:
                selected = g[g.action.eq(action)]
                rates.append(1000 * selected[metric].sum() / selected.reference_words.sum())
            ax.plot(rates, [i, i], color='#a5a9aa', lw=1)
            for rate,(_,color,marker) in zip(rates,codes,strict=True):
                ax.scatter(rate,i,marker=marker,s=24,edgecolor=color,facecolor='white',lw=1.3,zorder=3)
        ax.set(title=title,xlabel='Per 1,000 ref. words',xlim=(-.4, None),yticks=np.arange(len(groups)),yticklabels=labels)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    axes[0].set_ylabel('Meeting / device' if len(device_names)<=6 else 'Device')
    fig.legend(handles=[Line2D([],[],marker=m,color=c,ls='',markerfacecolor='white',label=a)
                        for a,c,m in [('Raw microphone',codes[0][1],'o'),('Separated streams',codes[1][1],'D')]],
               loc='outside lower center', ncol=2, frameon=False)
    caption=(f"Unmatched recognized words on {len(device_names)} NOTSOFAR device recording(s) from "
             f"{data.session.nunique()} meeting(s). Reference speaking intervals and the initial speaker "
             "assignment are held fixed. The left panel uses word midpoints outside all annotated turns, "
             "the middle panel uses midpoints with only other reference speakers active, and the right panel "
             "counts unmatched words temporally overlapping an identical token on another stream. Categories "
             "can overlap. The published source table also reports a 250 ms tolerance and unmapped words. "
             "These diagnostics do not establish acoustic hallucination or verbatim duplication.")
    save_figure(fig,name,caption,data)
    save(folder / 'summary.json',dict(devices=len(device_names),meetings=int(data.session.nunique()),
         rows=rows,parent_sha256=digest(parent),mapping_source_hashes=checked,figure=name,
         table_sha256=digest(Path('results/tables')/(name+'.csv')),details_sha256=digest(folder/'words.jsonl.gz'),
         driver_sha256=digest(__file__),scope='Each word can have more than one diagnostic. Both tolerances use the original utterance clocks.'))


if __name__=='__main__':
    main()
