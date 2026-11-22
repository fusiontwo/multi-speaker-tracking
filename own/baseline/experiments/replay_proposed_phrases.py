"""Score every decoded phrase, including added text absent from all source transcripts."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.patse.transcribe import tokens
from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save
from experiments.replay_phase_calibration import ROOT
from experiments.replay_phrase_attribution import phrases

OUT = Path('results/metrics/replay_proposed_phrases')
CONFIG = Path('configs/replay_proposed_phrases.json')


def attribution(slot, owners):
    if slot in owners:
        return 'intended_only' if len(owners) == 1 else 'shared_reference'
    return 'another_source_only' if owners else 'unmatched'


def analyze_recording(record, targets, spec):
    n = spec['primary_words']
    owners = defaultdict(set)
    for slot, target in targets.items():
        for phrase in phrases(target['reference'], n):
            owners[phrase].add(slot)
    segments = {
        slot: [(s['start'], s['end'], set(phrases(tokens(s['text']), n))) for s in result['segments']]
        for slot, result in record['asr'].items()
    }
    raw = set().union(*(p for _, _, p in segments.pop('raw')))
    if set(segments) != set(targets):
        raise ValueError('Target roster differs between inference and references')
    for slot, turns in segments.items():
        for segment_id, (start, end, decoded) in enumerate(turns):
            other = set().union(*(p for s, turns in segments.items() if s != slot
                                  for a, b, p in turns if min(b, end) - max(a, start) >= spec['minimum_overlap_seconds']))
            for p in sorted(decoded):
                yield dict(recording=record['recorded_path'], session=record['session'], slot=slot,
                           segment=segment_id, start=start, end=end, phrase=' '.join(p), in_raw=p in raw,
                           duplicate=p in other, reference_slots=sorted(owners[p]),
                           category=attribution(slot, owners[p]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads(CONFIG.read_text())
    inputs = list(read_jsonl(ROOT/'target_scores.jsonl'))
    grouped = defaultdict(dict)
    for row in inputs:
        grouped[row['recording']][row['slot']] = row
    if len(grouped) != 260 or len(inputs) != 616:
        raise ValueError('Incomplete original test cohort')
    frozen = digest(ROOT/'inference_protocol.json')
    evidence = OUT/'candidates.jsonl.gz'
    counts = Counter()
    with gzip.open(evidence, 'wt') as out:
        for key, targets in sorted(grouped.items()):
            rec = json.loads((ROOT/'recordings'/(Path(key).stem+'.json')).read_text())
            if rec['protocol_sha256'] != frozen or rec['recorded_path'] != key:
                raise ValueError('Stale recording inference')
            for item in analyze_recording(rec, targets, spec):
                counts[rec['session'], item['in_raw'], item['duplicate'], item['category']] += 1
                out.write(json.dumps(item, ensure_ascii=False)+'\n')
    aggregate = pd.DataFrame([(*k, v) for k, v in counts.items()],
                             columns=['session','in_raw','duplicate','category','count'])
    joints = OUT/'dialogue_counts.csv'
    aggregate.to_csv(joints, index=False)
    dialogues = sorted(aggregate.session.unique())
    idx = np.random.default_rng(spec['seed']).integers(0, len(dialogues), (spec['bootstrap_dialogues'], len(dialogues)))
    results = []
    for in_raw, duplicate in [(x,y) for x in (False,True) for y in (False,True)]:
        group = aggregate[(aggregate.in_raw == in_raw) & (aggregate.duplicate == duplicate)]
        grid = group.pivot(index='session', columns='category', values='count').reindex(
            index=dialogues, columns=spec['categories']).fillna(0).to_numpy()
        draws = grid[idx].sum(axis=1)
        draws = draws[draws.sum(axis=1)>0]
        limits = np.quantile(draws / draws.sum(axis=1,keepdims=True), [.025,.975],axis=0)
        total = int(grid.sum())
        for j, label in enumerate(spec['categories']):
            k = int(grid[:,j].sum())
            results.append(dict(in_raw=in_raw,duplicate=duplicate,category=label,count=k,
                                total=total,fraction=k/total,low=limits[0,j],high=limits[1,j]))
    summary = pd.DataFrame(results)
    fig, axes = plt.subplots(1,2,figsize=(7.2,2.8),sharey=True,layout='constrained')
    for ax, in_raw, title in zip(axes, [False,True], ['Absent from raw transcript', 'Present in raw transcript']):
        for duplicate,offset,color,mark,label in [(False,-.14,'#286981','o','One output'),(True,.14,'#ba704b','s','Multiple outputs')]:
            data=summary[(summary.in_raw==in_raw)&(summary.duplicate==duplicate)]
            ax.errorbar(np.arange(4)+offset,100*data.fraction,yerr=[100*(data.fraction-data.low).clip(lower=0),
                        100*(data.high-data.fraction).clip(lower=0)],color=color,fmt=mark,capsize=2,label=label)
        ax.set_xticks(np.arange(4),['Intended','Other','Shared','None'])
        ax.set_title(title,fontsize=9);ax.grid(axis='y',alpha=.18);ax.set_ylim(-3,103)
    axes[0].set_ylabel('Candidate phrases (%)')
    fig.supxlabel('Source transcript containing the decoded phrase',fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncols=2,frameon=False)
    save(fig,'replay_candidate_source_support',
         'All decoded four-word candidates on 616 target streams from 260 original recordings. Each sequence counts once in a target ASR segment. Source transcripts supply four mutually exclusive reference categories. Duplicate predictions require a matching phrase on another stream with at least 150 ms segment overlap. Raw presence uses the whole raw-channel transcript. Intervals resample all 65 source dialogues. Unmatched text need not represent generated sound.',summary)
    info=dict(recordings=len(grouped),dialogues=len(dialogues),target_streams=len(inputs),candidates=sum(counts.values()),
              conditions=results,source_scores_sha256=digest(ROOT/'target_scores.jsonl'),inference_protocol_sha256=frozen,
              config_sha256=digest(CONFIG),code_sha256=digest(__file__),ledger_sha256=digest(evidence),
              counts_sha256=digest(joints),scope=spec['scope'])
    (OUT/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
