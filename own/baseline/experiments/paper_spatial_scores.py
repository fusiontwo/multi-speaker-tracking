"""Score the frozen waveform-only decisions after decoding, with paired parent resampling."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from evaluation.io import digest, read_jsonl, write_jsonl
from scripts.serial_experiments import save

M = Path('results/metrics')
OUT = M/'paper_qualification/spatialnet'


def edits(ref, hyp):
    counts = Counter(op.tag for op in Levenshtein.editops(ref,hyp))
    return [counts[k] for k in ('insert','delete','replace')]


def summarize(rows):
    keys = list(rows[0]['edits'])
    totals = {}
    parents = sorted({r['parent'] for r in rows})
    for k in keys:
        ids = np.sum([r['edits'][k] for r in rows],axis=0)
        totals[k] = dict(zip(('I','D','S'),map(int,ids)))
        totals[k]['WER'] = float(ids.sum()/sum(r['words'] for r in rows))
    parent_counts = defaultdict(lambda: np.zeros(1+len(keys),dtype='int64'))
    for r in rows:
        parent_counts[r['parent']] += [r['words']]+[sum(r['edits'][k]) for k in keys]
    ci = {}
    if len(parents)>1:
        counts = np.stack([parent_counts[p] for p in parents])
        draw = np.random.default_rng(2026).integers(len(counts),size=(4000,len(counts)))
        boot = counts[draw].sum(axis=1)
        for k in keys:
            i=1+keys.index(k)
            totals[k]['WER_CI95'] = np.quantile(boot[:,i]/boot[:,0],[.025,.975]).tolist()
            ci[k]=np.quantile((boot[:,1]-boot[:,i])/boot[:,0],[.025,.975]).tolist()
    return dict(utterances=len(rows),words=sum(r['words'] for r in rows),recordings=len({r['recording'] for r in rows}),
                parents=parents, metrics=totals,paired_raw_gain_CI95=ci,
                oracle_slot_disagreements={m:sum(r['slots'][m][0]!=r['slots'][m][1] for r in rows) for m in ('2100','10000')})


def score(split,inputs,files):
    from evaluation.libricss_original_asr import word_error
    rawroot = M/f'libricss_original_asr_{split}'
    raw_summary=json.loads((rawroot/'summary.json').read_text())
    if split=='dev':
        scores = read_jsonl(rawroot/'scores.jsonl')
        raw_rows=next(r['utterances'] for r in scores if (r['lmwt'],r['word_insertion_penalty'])==(15,.5))
        hyp_file=rawroot/'asr/hypotheses.jsonl'
        if digest(hyp_file)!=raw_summary['asr_provenance']['predictions_sha256']:
            raise ValueError('Changed raw development decoder outputs')
        raw_hyp=next(r['hypotheses'] for r in read_jsonl(hyp_file) if (r['lmwt'],r['word_insertion_penalty'])==(15,.5))
        if any(raw_hyp[r['utterance_id']]!=r['hypothesis'] for r in raw_rows):
            raise ValueError('Development scores differ from fixed raw hypotheses')
    else:
        if digest(rawroot/'predictions.jsonl') != raw_summary['predictions_sha256']:
            raise ValueError('Raw predictions differ')
        raw_rows = read_jsonl(rawroot/'predictions.jsonl')
    raw={r['utterance_id']:r for r in raw_rows}
    meta = {}
    seen = set()
    partitions = defaultdict(set)
    for session in read_jsonl('results/manifests/sessions.jsonl'):
        if session['dataset']!='libricss':
            continue
        partitions[session['split']].add(session['leakage_group'])
        for u in session['utterances']:
            if session['split']=='dev':
                seen.add(u['source_utterance_id'])
            meta[u['utterance_id']]=(session['session'],session['leakage_group'],u['source_utterance_id'])
    assert not partitions['test'].intersection(partitions['dev'])
    previous = set(json.loads((M/'baseline_qualification/spatialnet/protocol.json').read_text())['input_ids'])
    streams=defaultdict(dict)
    for filename, sha in files.items():
        path=Path(filename)
        if digest(path)!=sha:
            raise ValueError(f'Changed batch: {path}')
        batch=json.loads(path.read_text())
        for field in ('source_commit','source_hashes','worker_sha256','assets','binaries','configuration','seed','device'):
            if batch['asr'][field]!=raw_summary['asr_provenance'][field]:
                raise ValueError(f'Raw and separated recognizers differ: {field}')
        m=path.parent.name
        for r in batch['rows']:
            if r['uid'] in streams[m]:
                raise ValueError('Duplicated stream decisions')
            streams[m][r['uid']]=r
    keys={r['utterance_id'] for r in inputs}
    if any(keys!=set(group) for group in [raw,*streams.values()]) or set(streams)!={'2100','10000'}:
        raise ValueError('Unpaired archive')
    records=[]
    for x in inputs:
        uid, ref=x['utterance_id'],x['reference']
        row=raw[uid]
        if row['reference']!=ref or row.get('source_sha256',x['audio_sha256'])!=x['audio_sha256']:
            raise ValueError('Raw reference or audio differs')
        rec,parent,source=meta[x['manifest_utterance_id']]
        costs={'raw':edits(ref,row['hypothesis'])}
        assert sum(costs['raw'])==row['word_errors'] and rec==x['session']
        slots={}
        for m in ('2100','10000'):
            separated=streams[m][uid]
            if separated['source_sha256']!=x['audio_sha256'] or separated['slot']!=int(np.argmax(separated['energy'])):
                raise ValueError('Audio or selector mismatch')
            errors=[edits(ref,h) for h in separated['hypotheses']]
            distances=[word_error(ref,h) for h in separated['hypotheses']]
            assert [sum(e) for e in errors]==distances
            blind,oracle=separated['slot'],int(np.argmin(distances))
            costs[m+'_energy']=errors[blind]
            costs[m+'_oracle']=errors[oracle]
            slots[m]=[blind,oracle]
        records.append(dict(uid=uid,recording=rec,parent=parent,source=source,seen_in_dev=source in seen,
                            prior_216=uid in previous,words=len(ref),reference=ref,raw_hypothesis=row['hypothesis'],
                            slots=slots,edits=costs))
    groups={'release':records}
    if split=='test':
        groups['source_disjoint']=[r for r in records if not r['seen_in_dev']]
        groups['source_disjoint_outside_216']=[r for r in groups['source_disjoint'] if not r['prior_216']]
    result={k:summarize(v) for k,v in groups.items()}
    expected = raw_summary['corrected_dev_min'] if split=='dev' else raw_summary
    assert sum(result['release']['metrics']['raw'][k] for k in ('I','D','S'))==expected['word_errors']
    ledger=OUT/split/'paired.jsonl'
    write_jsonl(ledger,records)
    summary=OUT/split/'scores.json'
    save(summary,dict(cohorts=result,ledger_sha256=digest(ledger),score_code_sha256=digest(__file__),
                      edit_alignment='RapidFuzz token editops; totals cross-checked against native scorer; tied minimum paths can partition I/D/S differently.',
                      prior_exposure='Raw and earlier 1000-update archive covered full test; 216 excerpts were previously scored with 2100. No tuning on new test outputs.',
                      CI='4000 paired parent-session resamples, seed 2026; release source utterances can recur across parents. Dev has one parent.'))
    return summary
