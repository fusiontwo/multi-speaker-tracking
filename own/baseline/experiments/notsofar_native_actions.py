"""Compare measured channel, spatial and adapted outputs under one speaker assignment."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import meeteval
from meeteval.wer.wer.time_constrained import align
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl
from evaluation.records import attach_prediction
from experiments.notsofar_word_attribution import assign_words, timed_reference, NORMALIZE
from scripts.serial_experiments import save

M = Path('results/metrics')
OUT = Path('results/recovery_oracle/notsofar_native_actions')
CFG = Path('configs/notsofar_native_actions.json')
MANIFEST = Path('results/manifests/sessions.jsonl')
FUSION = M/'notsofar_channel_fusion'
SPATIAL = M/'notsofar_challenge_nsd_spatial'
ADAPTED = M/'notsofar_device_adaptation'
ASR = M/'notsofar_native_whisper'
RAW = M/'notsofar_challenge_sc_nsd'


def read(p):
    return json.loads(p.read_text())


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Input checksum mismatch in {path}')
    return path


def fixed_words(reference, hypotheses, mapping, collar):
    """Align each identity once. Keep unmatched hypothesis words at their original time."""
    gt = defaultdict(list)
    pred = defaultdict(list)
    for w in reference:
        gt[w['speaker']].append(w)
    insertions = []
    for w in hypotheses:
        identity = mapping.get(w['speaker'])
        if identity is None:
            insertions.append(w)
        else:
            pred[identity].append(w)
    if set(pred) - set(gt):
        raise ValueError('Mapped speaker absent from reference')
    counts = defaultdict(Counter)
    for identity, target in gt.items():
        stream = pred[identity]
        if stream:
            pairs = align(meeteval.io.SegLST(target), meeteval.io.SegLST(stream),
                          collar=collar, style='seglst', reference_pseudo_word_level_timing='none',
                          hypothesis_pseudo_word_level_timing='none')
        else:
            pairs = ((a, None) for a in target)
        for a, b in pairs:
            if a is None:
                insertions.append(b)
            else:
                kind = 'del' if b is None else 'correct' if a['words'] == b['words'] else 'sub'
                counts[a['utterance_id']][kind] += 1
    ref_total = sum(sum(c.values()) for c in counts.values())
    used = sum(c['correct'] + c['sub'] for c in counts.values())
    if ref_total != len(reference) or used + len(insertions) != len(hypotheses):
        raise ValueError('Lost a reference or a recognized word')
    return counts, insertions


def measure_device(key, session, receipts, cfg, dest):
    sid, device = key.split('/')
    split = session['split']
    d = dest/key
    d.mkdir(parents=True, exist_ok=True)
    fusion, spatial, kd, raw, native = (root/split/key for root in (FUSION, SPATIAL, ADAPTED, RAW, ASR))
    kd = kd/'adapted'
    sources = [read(checked(p/'complete.json', sha)) for p, sha in zip(
        [fusion, spatial, kd], receipts, strict=True)]
    f, s, k = sources
    if not k['epochs']:
        return dict(status='excluded', reason=k['status'])
    prior = read(checked(raw/'complete.json', s['parent_sha256']))
    word = read(checked(native/'complete.json', f['inputs']['words']))
    if f['inputs']['parent'] != s['parent_sha256'] or k['epochs'] != 5:
        raise ValueError('Actions have different initial decoder or incomplete adaptation')
    for folder, r, files in [(fusion, f, ['profiles.json']), (kd, k, ['profiles.json']),
                             (spatial, s, ['profiles.json']), (raw, prior, ['metrics.json','profiles.json'])]:
        for name in files:
            checked(folder/name, r['files'][name])
    checked(native/'ctm.jsonl', word['word_sha256'])
    signature = dict(actions=receipts, decoder=s['parent_sha256'], words=word['word_sha256'],
                     evaluation=digest(CFG), source=digest(__file__), reference=digest(MANIFEST))
    marker = d/'complete.json'
    if marker.is_file():
        result = read(marker)
        if result['inputs'] != signature:
            raise ValueError('Scored device input changed')
        for p, h in result['files'].items():
            checked(d/p, h)
        return result
    profiles = read(fusion/'profiles.json')
    adapted = read(kd/'profiles.json')
    base = profiles[cfg['initial_action']]
    if base != adapted['before'] or base != read(raw/'profiles.json')['SC_initialized_NSD']:
        raise ValueError('Different baseline on the same physical device')
    profiles['spatial'] = read(spatial/'profiles.json')['NSD_spatial']
    profiles['adapted'] = adapted['after']
    metrics = read(raw/'metrics.json')['SC_initialized_NSD']
    ref_words = timed_reference(session)
    hyp = [dict(session_id=sid, start_time=r['start'], end_time=r['end'], words=w, speaker='mix')
           for r in read_jsonl(native/'ctm.jsonl') for w in NORMALIZE(r['word']).split()]
    rows = []
    with gzip.open(d/'unmatched_words.jsonl.gz','wt') as out:
        for action, segments in profiles.items():
            activity = attach_prediction(session, device, action, segments, metrics)
            aligned, inserted = fixed_words(ref_words, assign_words(hyp, segments), metrics['mapping'],
                                            cfg['word_collar_seconds'])
            for w in inserted:
                print(json.dumps(dict(w, action=action, recording=device)), file=out)
            for r in activity:
                c = aligned[r['utterance_id']]
                rows.append(dict(session=sid, recording=device, utterance_id=r['utterance_id'],
                    speaker=r['ground_truth_speaker'], start=r['start'], end=r['end'], overlap=r['overlap_ratio'],
                    action=action, coverage=r['mapped_activity_recall'], ref_words=sum(c.values()),
                    correct_words=c['correct'], substitutions=c['sub'], deletions=c['del']))
    table = d/'turn_actions.csv.gz'
    pd.DataFrame(rows).to_csv(table, index=False)
    result = dict(inputs=signature, status='scored', actions=list(profiles), n_turns=len(activity),
                  files={p:digest(d/p) for p in [table.name,'unmatched_words.jsonl.gz']})
    save(marker, result)
    return result


def analyze(table, actions, cfg, fixed=None):
    ids = ['session','recording','utterance_id']
    if table.duplicated(ids+['action']).any() or set(table.action) != set(actions):
        raise ValueError('Missing or duplicated action identity')
    def matrix(k):
        values = table.pivot(index=ids, columns='action', values=k)[actions]
        if values.isna().any().any():
            raise ValueError('Incomplete paired action matrix')
        return values
    coverage, words, correct = (matrix(k) for k in ['coverage','ref_words','correct_words'])
    if words.nunique(axis=1).ne(1).any():
        raise ValueError('Reference word denominator changed')
    base = cfg['initial_action']
    missing = coverage[base] < cfg['miss_below']
    covered = coverage[base] >= cfg['covered_at_least']
    positive = coverage >= cfg['covered_at_least']
    success = positive.mul(missing, axis=0)
    damage = (~positive).mul(covered, axis=0)
    lexical = (words > 0) & (words == correct)
    lexical_gain = (success & lexical).mul(~lexical[base], axis=0)
    lexical_damage = (~lexical).mul(lexical[base], axis=0)
    sole = success.sum(axis=1) == 1
    cells = [dict(action=a, recovered=int(success[a].sum()), damaged=int(damage[a].sum()),
             unique=int((success[a] & sole).sum()), recovered_with_all_ref_words_gained=int(lexical_gain[a].sum()),
             lost_full_reference_word_coverage=int(lexical_damage[a].sum())) for a in actions]
    best = min(cells, key=lambda x:(-x['recovered'], x['damaged'], actions.index(x['action'])))['action']
    if fixed is None:
        fixed = best
    union = success.any(axis=1)
    meetings = pd.DataFrame(dict(gap=union.astype(int)-success[fixed].astype(int),
                                 missed=missing.astype(int))).groupby(level='session').sum().to_numpy()
    ci = None
    if len(meetings) > 1:
        rng = np.random.default_rng(cfg['seed'])
        boot = meetings[rng.integers(0,len(meetings),(cfg['bootstrap_meeting_draws'],len(meetings)))].sum(1)
        valid = boot[:,1] > 0
        if valid.any():
            ci = np.quantile(boot[valid,0]/boot[valid,1],[.025,.975]).tolist()
    families = {'channels':[a for a in actions if a.startswith('ch_')], 'spatial':['spatial'], 'adapted':['adapted']}
    hits = pd.DataFrame({k:success[v].any(axis=1) for k,v in families.items()})
    family = {k:dict(recovered=int(hits[k].sum()), unique=int((hits[k] & (hits.sum(axis=1)==1)).sum())) for k in families}
    return dict(turn_instances=len(coverage), unique_reference_turns=len(coverage.index.droplevel('recording').unique()),
        meetings=len(meetings), initially_missed=int(missing.sum()), initially_covered=int(covered.sum()),
        initially_all_reference_words=int(lexical[base].sum()), actions=cells, families=family, best_fixed_hindsight=best,
        dev_fixed=fixed, any_action=int(union.sum()), any_with_all_ref_words_gained=int(lexical_gain.any(axis=1).sum()),
        oracle_gap_vs_dev_recoveries=int((union.astype(int)-success[fixed].astype(int)).sum()),
        gap_fraction_CI95=ci), success.loc[missing]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort',choices=['dev/scores','test/scores_first_pair','test/scores'])
    cohort = parser.parse_args().cohort
    split = cohort.split('/')[0]
    cfg = read(CFG)
    summaries = [p/cohort/n for p,n in [(FUSION,'summary.json'),(SPATIAL,'summary.json'),(ADAPTED,'KD.json')]]
    fusion, spatial, kd = [read(p)['receipts'] for p in summaries]
    if not set(fusion) == set(spatial) == set(kd):
        raise ValueError('Different source rosters')
    sessions = {s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==split}
    dest = OUT/cohort
    dest.mkdir(parents=True, exist_ok=True)
    receipts, excluded, tables = {}, {}, []
    actions = ['ch_'+'_'.join(map(str,sub)) for sub in read(Path('configs/notsofar_channel_fusion.json'))['subsets']]
    actions += ['spatial','adapted']
    for key in sorted(fusion):
        result = measure_device(key, sessions[key.split('/')[0]], [fusion[key],spatial[key]['activity'],kd[key]], cfg, dest)
        if result['status'] == 'excluded':
            excluded[key] = result['reason']
            continue
        if result['actions'] != actions:
            raise ValueError('Differences in registered action order')
        receipts[key] = digest(dest/key/'complete.json')
        tables.append(pd.read_csv(dest/key/'turn_actions.csv.gz',dtype={'speaker':str}))
    fixed = None if split=='dev' else read(OUT/'dev/scores/summary.json')['dev_fixed']
    stats, matrix = analyze(pd.concat(tables, ignore_index=True), actions, cfg, fixed)
    matrix.to_csv(dest/'initial_misses.csv.gz')
    save(dest/'summary.json',dict(**stats, receipts=receipts, excluded=excluded,
         inputs={str(p):digest(p) for p in summaries}, matrix_sha256=digest(dest/'initial_misses.csv.gz'),
         registered_config=digest(CFG), cohort=cohort,
         scope='Reference-conditioned activity recovery. Same physical device and reference-mic Whisper words across all actions. Fixed channel-zero diarization identity. Per-utterance reference token coverage excludes unattached insertions, which are saved with their times.'))
    print(json.dumps({k:stats[k] for k in ['turn_instances','initially_missed','any_action','families','dev_fixed']}))


if __name__ == '__main__':
    main()
