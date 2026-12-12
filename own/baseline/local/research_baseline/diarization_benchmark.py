"""Track B diarization benchmark: one scorer, shared references, shared recordings, shared analyses.

Why this exists. The published numbers of the diarization baselines cannot be compared with each
other: DiariZen and pyannote score AMI against the manual BUT `only_words` segments, Nemotron scores
against forced alignments, LS-EEND scores 100 ms frame labels. This tool re-reads the per-recording
hypotheses written by each official pipeline and scores every system on the same recordings and
evaluated regions, against each reference style, with the conventions of earlier public benchmarks:

* scorer: pyannote.metrics DiarizationErrorRate, overlap scored (skip_overlap=False), as in OpenBench
  (github.com/argmaxinc/OpenBench) and "Benchmarking Diarization Models" (arXiv 2509.26177);
* collar 0 is the primary setting (pyannote, DiariZen and Nemotron model cards); collar 0.25 s is kept
  as the secondary setting used by arXiv 2509.26177;
* corpus DER is duration weighted (sum of error time / sum of reference speech time); the unweighted
  mean of per-recording DER (the aggregation of arXiv 2509.26177) is reported next to it;
* speaker counting uses the OpenBench definitions: SCA = share of recordings with the exact speaker
  count, SCMAE = mean absolute count error;
* references: forced alignments (nttcslab-sp/diar-forced-alignment for AMI and AliMeeting, the same
  labels OpenBench and the Nemotron card use; FastMSS MFA labels for NOTSOFAR-1) and the manual
  segment annotations each corpus ships (BUT AMI-diarization-setup only_words, M2MeT TextGrids,
  NOTSOFAR-1 ground truth).

It never runs a model and never reads a score to choose a setting. Frame analyses use a 10 ms grid.

    .artifacts/env/community/bin/python research_baseline/diarization_benchmark.py --workers 8
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
OUT = ROOT / 'outputs'
HERE = Path(__file__).resolve().parent
VERSION = 4  # bump to invalidate cached scores after a change of definitions
FRAME = 0.01
DURATION_BINS = ((0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 1e9))
OVERLAP_BINS = ((0, 5), (5, 10), (10, 20), (20, 30), (30, 101))


# ----------------------------------------------------------------------------- reading
def rttm_turns(path, rename=None):
    """{uri: [(start, end, speaker)]} from one RTTM file."""
    found = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        part = line.split()
        if len(part) < 8 or part[0] != 'SPEAKER':
            continue
        start, duration = float(part[3]), float(part[4])
        if duration > 0:
            found[rename(part[1]) if rename else part[1]].append((start, start + duration, part[7]))
    return found


def many(paths, rename=None):
    merged = {}
    for path in paths:
        for uri, turns in rttm_turns(path, rename).items():
            assert uri not in merged, (uri, path)
            merged[uri] = turns
    return merged


def community_json(folder, rename=None):
    """The release benchmark stores speakers already mapped to reference names and leaves an unmatched
    speaker as an integer. Keeping the JSON type keeps the integer 3 apart from the string "3"."""
    found = {}
    for path in sorted(Path(folder).glob('*.test/json/*.json')):
        turns = [(t['start'], t['end'], f"{type(t['speaker']).__name__}:{t['speaker']}")
                 for t in json.loads(path.read_bytes())['diarization'] if t['end'] > t['start']]
        found[rename(path.stem) if rename else path.stem] = turns
    return found


def uem_rows(path, rename=None):
    regions = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        part = line.split()
        if len(part) >= 4:
            regions[rename(part[0]) if rename else part[0]].append((float(part[2]), float(part[3])))
    return dict(regions)


# ----------------------------------------------------------------------------- registry
def registry():
    recipe = ROOT / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'
    forced = ROOT / 'src/forced'
    nsf_rows = json.loads((ROOT / 'data/diarization-benchmarks/nsf/manifest.json').read_bytes())
    chime = {r['chime8_session']: r['uid'] for r in nsf_rows}
    to_uid = lambda u: chime.get(u, u)
    short = lambda uri: '_'.join(uri.split('_')[:2])  # R8002_M8002_MS802 -> R8002_M8002
    datasets = {
        'AMI test (16 meetings)': dict(
            recordings=16,
            uem=lambda: uem_rows(OUT / 'community-benchmark-sdm/protocol/test.uem'),
            references={
                'forced alignment (NTT diar-forced-alignment)': lambda: many(sorted((forced / 'AMI/test').glob('*.rttm'))),
                'manual segments (BUT only_words)': lambda: many([recipe / 'AMI/rttm']),
            }),
        'NOTSOFAR-1 eval-small (160 sessions)': dict(
            recordings=160,
            uem=lambda: {r['uid']: [(0.0, r['frames'] / 16000)] for r in nsf_rows},
            references={
                'forced alignment (FastMSS MFA)': lambda: many(sorted((ROOT / 'data/nsf-forced/eval').glob('*.rttm')), to_uid),
                'manual segments (NOTSOFAR GT, CHiME-8 normalized)': lambda: many([ROOT / 'data/diarizen-nsf-reference/rttm']),
                'manual segments (NOTSOFAR GT, all transcript segments)': lambda: many(sorted((ROOT / 'data/diarization-benchmarks/nsf').glob('*.rttm'))),
            }),
        'AliMeeting test far (20 meetings)': dict(
            recordings=20,
            uem=lambda: uem_rows(recipe / 'AliMeeting/all.uem', short),
            references={
                'forced alignment (NTT diar-forced-alignment)': lambda: many(sorted((forced / 'AliMeeting/Test_Ali_far').glob('*.rttm')), short),
                'manual segments (M2MeT TextGrid)': lambda: many([recipe / 'AliMeeting/rttm'], short),
            }),
    }
    flat = lambda folder, rename=None: (lambda: many(sorted((OUT / folder).glob('*.rttm')), rename))
    nemo = lambda folder, rename=None: (lambda: many(sorted((OUT / folder / 'rttm').glob('*.rttm')), rename))
    systems = []
    add = lambda system, dataset, channel, folder, load: systems.append(dict(system=system, dataset=dataset, input=channel, folder=folder, load=load))
    C1, DZ, DZ2 = 'pyannote Community-1', 'DiariZen WavLM-L-s80 (2-spk overlap)', 'DiariZen WavLM-L-s80 v2 (4-spk overlap)'
    LS = 'LS-EEND (AMI checkpoint, 8 kHz, max 4 speakers)'
    NM = 'Nemotron 3 streaming, latency {} s'
    ami, nsf, ali = list(datasets)
    sdm, ihm, sc, far = 'SDM (Array1-01)', 'IHM (Mix-Headset)', 'single channel (device ch0)', 'far-field microphone 1'
    add(C1, ami, sdm, 'community-benchmark-sdm', lambda: community_json(OUT / 'community-benchmark-sdm'))
    add(DZ, ami, sdm, 'diarizen-gpu-batch4-sdm', flat('diarizen-gpu-batch4-sdm'))
    add(DZ2, ami, sdm, 'diarizen-v2-sdm', flat('diarizen-v2-sdm'))
    add(LS, ami, sdm, 'research-lseend-rttm-ami-sdm', flat('research-lseend-rttm-ami-sdm'))
    # Nemotron rows use the scored runs of the release's pinned stack (PROTOCOL.md "Nemotron official dependency stack").
    official = lambda channel, latency: f'nemo-official-cu13-{channel}-{latency}'
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(NM.format(latency), ami, sdm, official('sdm', latency), nemo(official('sdm', latency)))
    add(C1, ami, ihm, 'community-benchmark-ihm', lambda: community_json(OUT / 'community-benchmark-ihm'))
    add(DZ, ami, ihm, 'diarizen-dicow-ihm', flat('diarizen-dicow-ihm'))
    add(DZ2, ami, ihm, 'research-diarizen-v2-ihm', flat('research-diarizen-v2-ihm'))
    add(LS, ami, ihm, 'research-lseend-rttm-ami-ihm', flat('research-lseend-rttm-ami-ihm'))
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(NM.format(latency), ami, ihm, official('ihm', latency), nemo(official('ihm', latency)))
    add(C1, nsf, sc, 'research-community-nsf', flat('research-community-nsf'))
    add(DZ, nsf, sc, 'diarizen-nsf', flat('diarizen-nsf'))
    add(DZ2, nsf, sc, 'diarizen-v2-nsf', flat('diarizen-v2-nsf'))
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(NM.format(latency), nsf, sc, official('nsf-sc', latency), nemo(official('nsf-sc', latency), to_uid))
    add(C1, ali, far, 'community-benchmark-alimeeting', lambda: community_json(OUT / 'community-benchmark-alimeeting', short))
    add(DZ, ali, far, 'diarizen-alimeeting', flat('diarizen-alimeeting', short))
    add(DZ2, ali, far, 'diarizen-v2-alimeeting', flat('diarizen-v2-alimeeting', short))
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(NM.format(latency), ali, far, official('ali-far', latency), nemo(official('ali-far', latency), short))
    return datasets, systems


# ----------------------------------------------------------------------------- scoring
def annotation(uri, turns):
    from pyannote.core import Annotation, Segment
    result = Annotation(uri=uri)
    for index, (start, end, speaker) in enumerate(turns):
        result[Segment(start, end), index] = speaker
    return result


def grid(turns, regions):
    """Binary activity [frames inside the evaluated regions, speakers] on the 10 ms grid."""
    speakers = sorted({speaker for _, _, speaker in turns})
    length = int(round(max(end for _, end in regions) / FRAME)) + 1
    active = np.zeros((length, len(speakers)), dtype=bool)
    for start, end, speaker in turns:
        active[int(round(start / FRAME)):max(int(round(end / FRAME)), int(round(start / FRAME))), speakers.index(speaker)] = True
    keep = np.zeros(length, dtype=bool)
    for start, end in regions:
        keep[int(round(start / FRAME)):int(round(end / FRAME))] = True
    return active[keep], speakers


def runs(mask):
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    change = np.flatnonzero(np.diff(padded))
    return change[::2], change[1::2]


def frame_analysis(reference, hypothesis, regions):
    from scipy.optimize import linear_sum_assignment
    ref, ref_speakers = grid(reference, regions)
    hyp, hyp_speakers = grid(hypothesis, regions) if hypothesis else (np.zeros((len(ref), 0), dtype=bool), [])
    frames = min(len(ref), len(hyp))
    ref, hyp = ref[:frames], hyp[:frames]
    cooccurrence = ref.astype(np.float32).T @ hyp.astype(np.float32) if hyp.shape[1] else np.zeros((ref.shape[1], 0))
    rows, cols = linear_sum_assignment(-cooccurrence) if cooccurrence.size else ((), ())
    mapping = {int(r): int(c) for r, c in zip(rows, cols) if cooccurrence[r, c] > 0}
    n_ref, n_hyp = ref.sum(1), hyp.sum(1)
    correct = np.zeros(frames, dtype=np.int64)
    mapped = np.zeros_like(ref)
    for r, c in mapping.items():
        mapped[:, r] = hyp[:, c]
        correct += ref[:, r] & hyp[:, c]
    miss = np.maximum(n_ref - n_hyp, 0)
    false_alarm = np.maximum(n_hyp - n_ref, 0)
    confusion = np.minimum(n_ref, n_hyp) - correct
    conditions = {}
    for name, where in (('non-speech', n_ref == 0), ('single speaker', n_ref == 1), ('overlap', n_ref >= 2)):
        conditions[name] = dict(seconds=float(where.sum() * FRAME), reference_speech_seconds=float(n_ref[where].sum() * FRAME),
                                missed_seconds=float(miss[where].sum() * FRAME), false_alarm_seconds=float(false_alarm[where].sum() * FRAME),
                                confusion_seconds=float(confusion[where].sum() * FRAME))
    speech = (n_ref >= 1).sum()
    overlap_ratio = float((n_ref >= 2).sum() / speech) if speech else 0.0
    # Reference turns: how much of each turn has no hypothesis speech at all, and how much is not
    # covered by the hypothesis speaker assigned to that reference speaker.
    turn_rows = {(lo, hi, condition): dict(turns=0, seconds=0.0, undetected_seconds=0.0, speaker_missed_seconds=0.0, fully_undetected_turns=0)
                 for lo, hi in DURATION_BINS for condition in ('mostly single speaker', 'mostly overlap')}
    silent = n_hyp == 0
    missed_run_seconds = []
    speakers_missing = []
    for index, speaker in enumerate(ref_speakers):
        starts, ends = runs(ref[:, index])
        speaker_miss = ref[:, index] & ~mapped[:, index]
        for a, b in zip(starts, ends):
            seconds = (b - a) * FRAME
            condition = 'mostly overlap' if (n_ref[a:b] >= 2).mean() > 0.5 else 'mostly single speaker'
            row = turn_rows[next((lo, hi, condition) for lo, hi in DURATION_BINS if lo <= seconds < hi)]
            undetected = silent[a:b].sum() * FRAME
            row['turns'] += 1
            row['seconds'] += seconds
            row['undetected_seconds'] += undetected
            row['speaker_missed_seconds'] += speaker_miss[a:b].sum() * FRAME
            row['fully_undetected_turns'] += int(undetected >= 0.99 * seconds)
        a, b = runs(speaker_miss)
        missed_run_seconds += ((b - a) * FRAME).tolist()
        total = float(ref[:, index].sum() * FRAME)
        covered = float((ref[:, index] & mapped[:, index]).sum() * FRAME)
        if total > 0 and covered < 0.1 * total:
            speakers_missing.append(dict(speaker=speaker, speech_seconds=total, covered_seconds=covered))
    return dict(frames=int(frames), overlap_ratio=overlap_ratio, conditions=conditions,
                turns=[dict(min_seconds=lo, max_seconds=hi, condition=c, **v) for (lo, hi, c), v in turn_rows.items()],
                missed_run_seconds=missed_run_seconds, missed_speakers=speakers_missing,
                reference_speakers=int((ref.sum(0) > 0).sum()), hypothesis_speakers=int((hyp.sum(0) > 0).sum()),
                frame_missed_seconds=float(miss.sum() * FRAME), frame_false_alarm_seconds=float(false_alarm.sum() * FRAME),
                frame_confusion_seconds=float(confusion.sum() * FRAME), frame_reference_seconds=float(n_ref.sum() * FRAME))


def score_recording(task):
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
    uri, reference, hypothesis, regions = task
    region = Timeline([Segment(a, b) for a, b in regions]).support()
    ref, hyp = annotation(uri, reference), annotation(uri, hypothesis)
    result = dict(recording=uri)
    for collar, tag in ((0.0, ''), (0.25, '_collar025')):
        parts = DiarizationErrorRate(collar=collar, skip_overlap=False)(ref, hyp, uem=region, detailed=True)
        for key, name in (('total', 'reference_speech_seconds'), ('missed detection', 'missed_seconds'),
                          ('false alarm', 'false_alarm_seconds'), ('confusion', 'confusion_seconds')):
            result[name + tag] = float(parts[key])
    result['JER_percent'] = 100 * float(JaccardErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=region))
    result.update(frame_analysis(reference, hypothesis, regions))
    return result


def digest(turns_by_uri):
    blob = json.dumps({uri: sorted((round(a, 6), round(b, 6), s) for a, b, s in turns) for uri, turns in sorted(turns_by_uri.items())})
    return hashlib.sha256(blob.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'diarization')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--only-dataset')
    args = parser.parse_args()
    cache = args.output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    datasets, systems = registry()
    scored = []
    with ProcessPoolExecutor(args.workers) as pool:
        for dataset, spec in datasets.items():
            if args.only_dataset and args.only_dataset not in dataset:
                continue
            regions = spec['uem']()
            references = {name: load() for name, load in spec['references'].items()}
            for name, reference in references.items():
                assert len(reference) == spec['recordings'] and set(reference) <= set(regions), (dataset, name, len(reference))
            for system in (s for s in systems if s['dataset'] == dataset):
                if not (OUT / system['folder']).is_dir():
                    print('not run yet:', system['system'], '|', dataset, '|', system['input'], flush=True)
                    continue
                hypotheses = system['load']()
                expected = set(next(iter(references.values())))
                if not expected <= set(hypotheses):
                    print('incomplete:', system['system'], '|', dataset, '|', system['input'], len(expected & set(hypotheses)), '/', len(expected), flush=True)
                    continue
                hypotheses = {uri: hypotheses[uri] for uri in expected}
                for name, reference in references.items():
                    key = hashlib.sha256(json.dumps([VERSION, system['system'], dataset, system['input'], name, digest(hypotheses), digest(reference),
                                                     sorted((u, regions[u]) for u in expected)]).encode()).hexdigest()
                    store = cache / (key + '.json')
                    if store.is_file():
                        rows = json.loads(store.read_bytes())
                    else:
                        rows = list(pool.map(score_recording, [(uri, reference[uri], hypotheses[uri], regions[uri]) for uri in sorted(expected)]))
                        pending = store.with_suffix('.pending')
                        pending.write_text(json.dumps(rows))
                        pending.replace(store)
                    scored.append((dict(dataset=dataset, input=system['input'], system=system['system'], reference=name,
                                        hypothesis_folder=system['folder']), rows))
                    total = sum(r['reference_speech_seconds'] for r in rows)
                    errors = sum(r['missed_seconds'] + r['false_alarm_seconds'] + r['confusion_seconds'] for r in rows)
                    print(f"{100 * errors / total:6.2f}  {system['system']} | {dataset} | {system['input']} | {name}", flush=True)
    tables = args.output
    if args.only_dataset:  # a filtered run must not replace the complete tables
        tables = args.output / 'partial'
        tables.mkdir(exist_ok=True)
    write_tables(tables, scored)


def pct(numerator, denominator):
    return 100 * numerator / denominator if denominator else float('nan')


def write_tables(output, scored):
    tables = defaultdict(list)
    for head, rows in scored:
        speech = sum(r['reference_speech_seconds'] for r in rows)
        miss, fa, conf = (sum(r[k] for r in rows) for k in ('missed_seconds', 'false_alarm_seconds', 'confusion_seconds'))
        speech25 = sum(r['reference_speech_seconds_collar025'] for r in rows)
        error25 = sum(r['missed_seconds_collar025'] + r['false_alarm_seconds_collar025'] + r['confusion_seconds_collar025'] for r in rows)
        per_file = [pct(r['missed_seconds'] + r['false_alarm_seconds'] + r['confusion_seconds'], r['reference_speech_seconds']) for r in rows]
        runs_all = np.array([s for r in rows for s in r['missed_run_seconds']] or [0.0])
        tables['summary'].append(dict(
            **head, recordings=len(rows), DER_percent=pct(miss + fa + conf, speech), missed_percent=pct(miss, speech),
            false_alarm_percent=pct(fa, speech), confusion_percent=pct(conf, speech),
            DER_collar025_percent=pct(error25, speech25), DER_mean_of_recordings_percent=float(np.mean(per_file)),
            JER_percent=float(np.mean([r['JER_percent'] for r in rows])),
            speaker_count_accuracy_percent=pct(sum(r['reference_speakers'] == r['hypothesis_speakers'] for r in rows), len(rows)),
            speaker_count_MAE=float(np.mean([abs(r['reference_speakers'] - r['hypothesis_speakers']) for r in rows])),
            recordings_with_too_many_speakers=sum(r['hypothesis_speakers'] > r['reference_speakers'] for r in rows),
            recordings_with_too_few_speakers=sum(r['hypothesis_speakers'] < r['reference_speakers'] for r in rows),
            reference_speech_hours=speech / 3600,
            missed_reference_speakers=sum(len(r['missed_speakers']) for r in rows),
            missed_run_mean_seconds=float(runs_all.mean()), missed_run_median_seconds=float(np.median(runs_all))))
        for r in rows:
            tables['per_recording'].append(dict(
                **head, recording=r['recording'], DER_percent=pct(r['missed_seconds'] + r['false_alarm_seconds'] + r['confusion_seconds'], r['reference_speech_seconds']),
                missed_seconds=r['missed_seconds'], false_alarm_seconds=r['false_alarm_seconds'], confusion_seconds=r['confusion_seconds'],
                reference_speech_seconds=r['reference_speech_seconds'], JER_percent=r['JER_percent'],
                reference_speakers=r['reference_speakers'], hypothesis_speakers=r['hypothesis_speakers'],
                overlap_ratio_percent=100 * r['overlap_ratio'], missed_reference_speakers=len(r['missed_speakers'])))
            for speaker in r['missed_speakers']:
                tables['missed_speakers'].append(dict(**head, recording=r['recording'], **speaker))

        def pooled(group, label, name):
            for value in sorted({label(r) for r in rows}):
                part = [r for r in rows if label(r) == value]
                seconds = sum(r['reference_speech_seconds'] for r in part)
                tables[group].append(dict(
                    **head, **{name: value}, recordings=len(part),
                    DER_percent=pct(sum(r['missed_seconds'] + r['false_alarm_seconds'] + r['confusion_seconds'] for r in part), seconds),
                    missed_percent=pct(sum(r['missed_seconds'] for r in part), seconds),
                    false_alarm_percent=pct(sum(r['false_alarm_seconds'] for r in part), seconds),
                    confusion_percent=pct(sum(r['confusion_seconds'] for r in part), seconds),
                    speaker_count_accuracy_percent=pct(sum(r['reference_speakers'] == r['hypothesis_speakers'] for r in part), len(part)),
                    mean_hypothesis_speakers=float(np.mean([r['hypothesis_speakers'] for r in part])),
                    reference_speech_hours=seconds / 3600))

        pooled('by_reference_speaker_count', lambda r: r['reference_speakers'], 'reference_speakers')
        pooled('by_overlap_ratio', lambda r: next(f'{lo}-{hi if hi <= 100 else 100}%' for lo, hi in OVERLAP_BINS if lo <= 100 * r['overlap_ratio'] < hi),
               'recording_overlap_ratio')
        for condition in ('non-speech', 'single speaker', 'overlap'):
            part = [r['conditions'][condition] for r in rows]
            seconds = sum(p['reference_speech_seconds'] for p in part)
            tables['by_frame_condition'].append(dict(
                **head, frame_condition=condition, hours=sum(p['seconds'] for p in part) / 3600, reference_speech_hours=seconds / 3600,
                missed_percent_of_condition_speech=pct(sum(p['missed_seconds'] for p in part), seconds),
                false_alarm_percent_of_condition_speech=pct(sum(p['false_alarm_seconds'] for p in part), seconds),
                confusion_percent_of_condition_speech=pct(sum(p['confusion_seconds'] for p in part), seconds),
                missed_hours=sum(p['missed_seconds'] for p in part) / 3600, false_alarm_hours=sum(p['false_alarm_seconds'] for p in part) / 3600,
                confusion_hours=sum(p['confusion_seconds'] for p in part) / 3600))
        merged = defaultdict(lambda: defaultdict(float))
        for r in rows:
            for turn in r['turns']:
                slot = merged[(turn['min_seconds'], turn['max_seconds'], turn['condition'])]
                for key in ('turns', 'seconds', 'undetected_seconds', 'speaker_missed_seconds', 'fully_undetected_turns'):
                    slot[key] += turn[key]
        for (lo, hi, condition), slot in sorted(merged.items()):
            tables['missed_speech_by_turn_length'].append(dict(
                **head, reference_turn_seconds=f'{lo}-{hi}' if hi < 1e8 else f'>={lo}', turn_condition=condition, turns=int(slot['turns']),
                hours=slot['seconds'] / 3600, undetected_speech_percent=pct(slot['undetected_seconds'], slot['seconds']),
                not_attributed_to_matched_speaker_percent=pct(slot['speaker_missed_seconds'], slot['seconds']),
                fully_undetected_turns_percent=pct(slot['fully_undetected_turns'], slot['turns'])))
        missed_total = runs_all.sum()
        for lo, hi in DURATION_BINS:
            inside = runs_all[(runs_all >= lo) & (runs_all < hi)]
            tables['missed_runs_by_length'].append(dict(
                **head, missed_run_seconds=f'{lo}-{hi}' if hi < 1e8 else f'>={lo}', runs=int(len(inside)),
                share_of_missed_time_percent=pct(float(inside.sum()), float(missed_total))))
    for name, rows in tables.items():
        with (output / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('wrote', output, {name: len(rows) for name, rows in tables.items()})


if __name__ == '__main__':
    main()
