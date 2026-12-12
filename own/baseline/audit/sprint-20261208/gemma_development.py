"""Score saved free generations with fixed speaker slots and the registered paired verdicts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'recipes/phasecoder_llm_20261202'))
import pllm_common as common
import pllm_score_independent as independent

OUT = HERE.parent / 'final-20261206/gemma'


def read(path):
    return json.loads(path.read_bytes())


def split_members(split, scene_ids=None):
    rooms, utterances, speakers, spoken_texts = set(), set(), set(), set()
    found = set()
    with (common.OUT / f'data/specs-{split}.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if scene_ids is not None and row['id'] not in scene_ids:
                continue
            found.add(row['id'])
            rooms.add(tuple(row['room']))
            for source in row['sources']:
                utterances.add(source['utt'])
                speakers.add(source['spk'])
                if not source['dropped']:
                    spoken_texts.add(tuple(independent.normalise(source['text'])))
    if scene_ids is not None and found != scene_ids:
        raise ValueError(f'Missing {split} scenes: {sorted(scene_ids - found)}')
    return rooms, utterances, speakers, spoken_texts


def matched(path):
    tally = Counter()
    rows = [r for r in read(path)['rows'] if r['split'] == 'val']
    assert len({r['id'] for r in rows}) == 4
    for r in rows:
        assert len(r['generation']) == len(r['answer']) == 2
        parsed = [common.parse_fields(g['text']) for g in r['generation']]
        refs = [common.parse_fields(s) for s in r['answer']]
        tally['pairs'] += 1
        tally['bearing_fields_changed_on_rotation'] += sum(
            k in parsed[0] and k in parsed[1] and parsed[0][k] != parsed[1][k]
            for k in refs[0] if k[0] == 'azimuth_degrees')
        tally['paired_bearing_fields'] += 2
        for prediction, ref in zip(parsed, refs, strict=True):
            assert len(ref) == 6
            matched_fields = [k for k in ref if k in prediction and prediction[k] == ref[k]]
            tally['replies'] += 1
            tally['all_six_exact'] += len(matched_fields) == 6
            for field, _ in ref:
                tally[field + '_total'] += 1
            for field, _ in matched_fields:
                tally[field + '_exact'] += 1
    return dict(step=read(path)['step'], source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **tally)


def transcription(task, panel):
    """Keep chronological speaker slots; absent text contributes all reference deletions."""
    errors = words = empty_targets = empty_exact = ended = 0
    for row in panel:
        for reply, ref in zip(row['generated'], row['reference'], strict=True):
            ended += reply['ended']
            if task == 'T3':
                expected = common.parse_fields(ref)
                predicted = common.parse_fields(reply['text'])
                fields = [('transcript', n) for n in (1, 2)]
                pairs = [(expected[k], predicted.get(k)) for k in fields]
            else:
                pairs = [(independent.t4_hyp(ref), independent.t4_hyp(reply['text']))]
                if ref.strip() == 'none':
                    empty_targets += 1
                    empty_exact += reply['text'].strip() == 'none'
            for target, hypothesis in pairs:
                ref_words = independent.normalise(target)
                hyp_words = independent.normalise(hypothesis) if isinstance(hypothesis, str) else []
                words += len(ref_words)
                errors += independent.edit_distance(ref_words, hyp_words)
    return dict(word_errors=errors, reference_words=words, completed_replies=ended,
                **(dict(none_expected=empty_targets, none_exact=empty_exact) if task == 'T4' else {}))


def task_fields(task, panel):
    if task not in ('T1','T2','T3'):
        return {}
    counts = Counter()
    for row in panel:
        for ref, generated in zip(row['reference'], row['generated'], strict=True):
            text = generated['text']
            if task == 'T2':
                assert ref in ('yes','no')
                answer = common.norm_text(text).split()[:1]
                counts[ref+'_expected'] += 1
                counts[ref+'_correct'] += answer == [ref]
                counts['unparsed'] += answer not in (['yes'], ['no'])
                continue
            expected = common.parse_fields(ref)
            prediction = common.parse_fields(text)
            fields = {k:v for k,v in expected.items() if k[0] != 'transcript'}
            assert len(fields) == 6
            all_exact = True
            for key, value in fields.items():
                exact = key in prediction and prediction[key] == value
                all_exact = all_exact and exact
                if isinstance(value, float):
                    counts[key[0]+'_expected'] += 1
                    counts[key[0]+'_exact'] += exact
                else:
                    assert value is None
                    counts['absent_expected'] += 1
                    counts['absent_exact'] += exact
            counts['six_fields_expected'] += 1
            counts['six_fields_exact'] += all_exact
    return dict(counts)


def stages(step):
    stages = {}
    for end in (2000, 3500, 5000, 8000, 11000):
        if end > step:
            break
        for prefix in ('tasks-dry', 'tasks'):
            folder = OUT / f'{prefix}-{end}'
            rows = [read(f) for f in sorted(folder.glob('T*-*.json'))]
            if len(rows) != 16:
                continue
            tasks = {}
            for task in ('T1', 'T2', 'T3', 'T4'):
                panel = [r for r in rows if r['task'] == task]
                assert len({r['id'] for r in panel}) == 4 and all(r['step'] == end for r in panel)
                tasks[task] = dict(pairs=len(panel), free_pair_hits=sum(
                    r['free_pair']['strictly_prefers_own_on_both'] for r in panel),
                    teacher_pair_hits=sum(r['teacher_correct'] for r in panel),
                    exact_replies=sum(g['text'].strip() == target.strip() for r in panel
                                      for g, target in zip(r['generated'], r['reference'], strict=True)),
                    replies=sum(len(r['generated']) for r in panel), field_counts=task_fields(task, panel))
                if task in ('T3', 'T4'):
                    tasks[task]['transcription'] = transcription(task, panel)
            stages[folder.name] = tasks
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--progress', type=Path, default=HERE / 'gemma-progress.json')
    parser.add_argument('--output', type=Path, default=HERE / 'gemma-development.json')
    args = parser.parse_args()
    progress = read(args.progress)
    step = progress['step']
    matches = [p for p in sorted((OUT / 'matched-dev').glob('dev-*.json'))
               if 2000 <= int(p.stem.split('-')[1]) <= step]
    train, dev = split_members('train'), split_members('val')
    membership = {}
    identity_fields = ('room_dimensions', 'utterance_paths', 'speaker_ids')
    for key, left, right in zip((*identity_fields, 'audible_transcripts'), train, dev, strict=True):
        membership[key] = dict(train=len(left), development=len(right), intersection=len(left & right))
    assert all(membership[key]['intersection'] == 0 for key in identity_fields)
    out = dict(training_checkpoint=progress['sha256'], through_step=step, split_membership=membership,
               matched_T1=[matched(p) for p in matches], development_pairs=stages(step))
    dest = args.output
    pending = dest.with_suffix('.pending')
    pending.write_text(json.dumps(out, indent=2) + '\n')
    pending.replace(dest)


if __name__ == '__main__':
    main()
