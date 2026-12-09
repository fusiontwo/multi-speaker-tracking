"""Summarize the original G3 streams, including literal no-target replies and generation termination."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent/'final-20261206/gemma'
sys.path.insert(0, str(HERE.parent/'completion-20261203/gemma'))
sys.path.insert(0, str(HERE))
from paired_verdict import pair
from gemma_development import split_members
import pllm_common as common


def read(path):
    return json.loads(path.read_bytes())


def membership(gate):
    roster = HERE.parent/'completion-20261203/gemma/g3-roster.json'
    assert hashlib.sha256(roster.read_bytes()).hexdigest() == gate['roster']
    selected = {task: [[r['id'], r['qa']] for r in rows] for task, rows in gate['cases'].items()}
    assert selected == read(roster)['heldout']
    scene_ids = {sid for rows in selected.values() for sid, _ in rows}
    held = split_members('test', scene_ids)
    groups = {'g3': held, 'train': split_members('train'), 'development': split_members('val')}
    # LibriSpeech utterance IDs remain comparable even when the enclosing split differs.
    fields = ('room_dimensions', 'utterance_ids', 'speaker_ids', 'audible_transcripts')
    members = {split: dict(zip(fields, (rooms, {Path(p).stem for p in paths}, speakers, texts), strict=True))
               for split, (rooms, paths, speakers, texts) in groups.items()}
    result = {}
    for key in fields:
        cohort = members['g3'][key]
        result[key] = dict(registered=len(cohort), shared_with_train=len(cohort & members['train'][key]),
                           shared_with_development=len(cohort & members['development'][key]))
    return dict(roster_sha256=gate['roster'], scenes=len(scene_ids), fields=result)


def score(step):
    folder = TRAIN/f'original-g3-{step}'
    gate = read(folder/'g3-verdict.json')
    registered = read(folder/'g3-scores.json')
    scores = {}
    for task, cases in gate['cases'].items():
        panels = {}
        recovered = 0
        for case in cases:
            sid, qi = case['id'], case['qa']
            modes = ['sft','zero','temporal','different_spatial','rotation_reference','rotation_plus90']
            if task == 'T4':
                modes.append('query')
            rows = {m:read(folder/'g3-predictions'/f'{m}-{sid}-{qi}.json') for m in modes}
            base = rows['sft']
            for m,r in rows.items():
                assert r['adapter_sha256'] == gate['checkpoint'] and r['mono_sha256'] == base['mono_sha256']
                assert (r['id'],r['qa'],r['task'],r['mode']) == (sid,qi,task,m)
                ids = r['generated_token_ids']
                assert r['reached_eot'] == (ids[-1] == 106) and 106 not in ids[:-1]
                assert len(ids) == r['new_tokens'] + int(r['reached_eot'])
                assert len(ids) <= 1024 and (r['reached_eot'] or len(ids) == 1024)
                if m in ('zero','temporal','different_spatial'):
                    assert base['prompt_sha256'] == r['prompt_sha256'] and base['reference'] == r['reference']
                if m == 'zero':
                    assert base['projected_sha256'] != r['projected_sha256']
                counts = panels.setdefault(m, Counter())
                counts['replies'] += 1
                counts['terminated'] += r['reached_eot']
                counts['changed_from_native'] += r['prediction'] != base['prediction']
                counts['exact_text'] += r['prediction'].strip() == r['reference'].strip()
                if task == 'T4' and r['reference'].strip() == 'none':
                    counts['none_reference'] += 1
                    counts['literal_none'] += r['prediction'].strip().casefold() == 'none'
                    counts['nonempty_normalized_away'] += bool(r['prediction'].strip()) and not common.norm_text(r['prediction'])
            a,b = (rows['sft'],rows['query']) if task=='T4' else (rows['rotation_reference'],rows['rotation_plus90'])
            verdict = pair(task,a,b)
            assert verdict == case['expected_change']
            recovered += verdict['strictly_prefers_own_on_both']
        assert recovered == gate['hits'][task] and len(cases) == 2
        scores[task] = dict(g3_hits=recovered, modes=panels)
        if task in ('T2','T4'):
            scores[task]['registered_accuracy_pct'] = {
                m:registered[m]['primary'][task]['accuracy_pct'] for m in ('sft','zero','temporal','different_spatial')}
    return dict(step=step, checkpoint=gate['checkpoint'], tasks=scores, split_membership=membership(gate))


if __name__ == '__main__':
    info = score(int(sys.argv[1]))
    if len(sys.argv) > 2:
        dest = Path(sys.argv[2])
        temp = dest.with_suffix('.pending')
        temp.write_text(json.dumps(info,indent=2)+'\n')
        temp.replace(dest)
    else:
        print(json.dumps(info,indent=2))
