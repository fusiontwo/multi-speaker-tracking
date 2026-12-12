"""Independently recount chronological T3 and requested T4 words from saved generated text."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'recipes/phasecoder_llm_20261202'))
import pllm_common as common
import pllm_score as score_a
import pllm_score_independent as score_b


def main(summary):
    stages = json.loads(summary.read_bytes())['development_pairs']
    for folder, tasks in stages.items():
        for task in ('T3', 'T4'):
            errors = words = replies = 0
            for path in sorted((HERE.parent/'final-20261206/gemma'/folder).glob(task+'-*.json')):
                row = json.loads(path.read_bytes())
                for reply, target in zip(row['generated'], row['reference'], strict=True):
                    if task == 'T3':
                        ref, hyp = score_b.scan(target), score_b.scan(reply['text'])
                        pairs = [(ref['transcript', i], hyp.get(('transcript', i))) for i in (1, 2)]
                    else:
                        pairs = [(score_a.t4_hyp(target), score_a.t4_hyp(reply['text']))]
                    for ref_text, hyp_text in pairs:
                        r = common.norm_text(ref_text).split()
                        h = common.norm_text(hyp_text).split() if isinstance(hyp_text, str) else []
                        errors += Levenshtein.distance(r, h)
                        words += len(r)
                    replies += 1
            saved = tasks[task]['transcription']
            assert replies == tasks[task]['replies'] and (errors, words) == (saved['word_errors'], saved['reference_words'])
            print(folder, task, errors, words)


def verify_t4_sources(summary):
    """Check per-speaker counts using stored annotations and a second edit-distance implementation."""
    from collections import Counter
    sys.path.insert(0, str(HERE))
    from gemma_full_development import SPECS, TRAIN
    scenes = {row['id']: row for row in map(json.loads, SPECS.read_text().splitlines())}

    def classify(rows):
        groups = {}

        def words(text):
            return common.norm_text(text).split()

        for row in rows:
            scene = scenes[row['id']]
            q = scene['qa'][row['qa']]
            idx = q['target_source']
            assert q['answer'] == row['reference']
            speaker = 'none' if idx is None else f'source_{idx + 1}'
            counts = groups.setdefault(speaker, Counter())
            ref = [] if idx is None else words(scene['sources'][idx]['text'])
            hyp = words(score_a.t4_hyp(row['prediction']))
            counts['questions'] += 1
            counts['reference_words'] += len(ref)
            counts['word_errors'] += Levenshtein.distance(ref, hyp)
            if row['prediction'].strip() == 'none':
                key = 'literal_none'
            elif idx is not None and hyp == ref:
                key = 'exact_target_transcript'
            elif any(hyp == words(s['text']) for i, s in enumerate(scene['sources']) if i != idx and not s['dropped']):
                key = 'exact_other_audible_transcript'
            else:
                key = 'other_reply'
            counts[key] += 1
        return groups

    results = json.loads(summary.read_bytes())
    if results['step'] == 5000:
        import hashlib
        from gemma_t4_targets import physical_t4_target
        assert results['specs_sha256'] == hashlib.sha256(SPECS.read_bytes()).hexdigest()
        keys = Counter()
        controls = []
        for sid, scene in scenes.items():
            for qi, q in enumerate(scene['qa']):
                if q['task'] == 'T4':
                    assert q['target_source'] == physical_t4_target(scene, q)
                    keys[str(q['target_source'])] += 1
                    controls.append(dict(id=sid, qa=qi, reference=q['answer'], prediction=''))
        assert dict(keys) == results['development_target_counts']
        assert len(controls) == results['development_questions'] == results['empty_reply_checks']
        assert sum(c['other_reply'] for c in classify(controls).values()) == len(controls)
        alt = []
        for row in controls:
            scene = scenes[row['id']]
            index = scene['qa'][row['qa']]['target_source']
            others = [s['text'] for i, s in enumerate(scene['sources']) if not s['dropped'] and i != index]
            if others:
                alt.append(dict(row, prediction='[' + others[0] + ']'))
        assert len(alt) == results['alternate_audible_reference_checks']
        assert sum(c['exact_other_audible_transcript'] for c in classify(alt).values()) == len(alt)
        actual = []
        for filename, digest in results['input_rows'].items():
            source = TRAIN / 'tasks-dry-5000' / filename
            assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
            r = json.loads(source.read_bytes())
            qi, = [i for i, q in enumerate(scenes[r['id']]['qa']) if q['task'] == 'T4' and q['answer'] == r['reference'][0]]
            actual.append(dict(id=r['id'], qa=qi, reference=r['reference'][0], prediction=r['generated'][0]['text']))
        assert classify(actual) == results['original_dry_development']
    else:
        step = results['step']
        assert step in (8000, 11000)
        folder = TRAIN / f'full-development-{step}'
        for mode, group in results['modes'].items():
            rows = [json.loads(p.read_bytes()) for p in folder.glob(f'*-{mode}.json')]
            actual = [r for r in rows if r['task'] == 'T4']
            counts = classify(actual)
            assert len(actual) == 32 and counts == group['tasks']['T4']['transcription_by_requested_source']
    print('Verified T4 word errors and exact alternate speakers at Adam', results['step'])


def verify_locations(path):
    result = json.loads(path.read_bytes())
    root = HERE.parent/'final-20261206/gemma'
    specs = HERE.parents[1]/'.artifacts/outputs/phasecoder-llm-20261202/data/specs-val.jsonl'
    scenes = {s['id']: s for s in map(json.loads, specs.read_text().splitlines())}
    step = result['step']
    for mode, entry in result['modes'].items():
        for task, metrics in entry['tasks'].items():
            if task not in ('T1', 'T3'):
                continue
            if step == 2000:
                rows = [json.loads(p.read_bytes()) for p in (root/'t1-controls-2000').glob('val-t1-*.json')]
            else:
                rows = [json.loads(p.read_bytes()) for p in (root/f'full-development-{step}').glob(f'*-{mode}.json')]
                rows = [row for row in rows if row['task'] == task]
            groups = defaultdict(Counter)
            for row in rows:
                assert row['checkpoint'] == result['checkpoint']
                ref = score_b.scan(row['reference'])
                hyp = score_b.scan(row['predictions'][mode]['text'] if step == 2000 else row['prediction'])
                fields = [(key, ref[key]) for key in ref if key[0] != 'transcript']
                count = len(score_b.audible(scenes[row['id']]))
                assert len(fields) == 6 and sum(val is not None for _, val in fields) == 3*count
                stats = groups[str(count)]
                matched = []
                for key, val in fields:
                    hit = key in hyp and val == hyp[key]
                    field = 'absent' if val is None else key[0]
                    stats[field+'_expected'] += 1
                    stats[field+'_exact'] += hit
                    matched.append(hit)
                stats['six_fields_expected'] += 1
                stats['six_fields_exact'] += all(matched)
            assert len(rows) == metrics['questions'] == 32
            assert dict(groups) == metrics['fields_by_audible_speakers']
    print('Verified location fields by the number of audible speakers at Adam', step)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--t4-sources':
        verify_t4_sources(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--locations':
        verify_locations(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/'gemma-development.json')
