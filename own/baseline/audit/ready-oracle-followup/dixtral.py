"""Audit saved READY Dixtral data on CPU. Run with .artifacts/env/dixtral/bin/python -B."""
import ast
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from rapidfuzz.distance import Levenshtein

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ART = BASE / '.artifacts'
SRC = ART / 'src/dixtral'
INPUTS = BASE / 'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return list(map(json.loads, f))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def masks(cut, origin):
    tracks = [(t['offset'], t['cut']) for t in cut['tracks'] if t['type'] != 'PaddingCut'] if 'tracks' in cut else [(0, cut)]
    intervals = {}
    for i, (offset, track) in enumerate(tracks):
        sup, = track['supervisions']
        uid = Path(origin['wavs'][i]).stem
        spk = origin['speakers'][i]
        assert uid == sup['id'] == track['recording']['id'] and spk == sup['speaker']
        assert track['recording']['sampling_rate'] == 16000 and track['channel'] == 0
        assert track['start'] == sup['start'] == 0 and sup['text'] == origin['texts'][i]
        assert abs(origin['delays'][i] - offset) <= 5.1e-9
        assert origin['durations'][i] == sup['duration'] == track['duration']
        start = round(offset, 8)
        intervals[spk] = (uid, start, round(start + sup['duration'], 8))
    assert len(intervals) == len(origin['wavs'])
    duration = max(end for _, _, end in intervals.values())
    samples = math.floor(round(duration * 16000, 8) + 0.5)
    frames = 1500 * ((samples + 479999) // 480000)
    active = np.zeros((len(intervals), frames), dtype=bool)
    speakers = sorted(intervals)
    for i, spk in enumerate(speakers):
        _, start, end = intervals[spk]
        active[i, int(start * 16000 / 320):math.ceil(end * 16000 / 320)] = True
    count = active.sum(axis=0)
    classes = {spk: np.select([count == 0, a & (count == 1), ~a], [0, 1, 2], default=3).astype('uint8')
               for spk, a in zip(speakers, active)}
    return intervals, duration, classes


def runs(classes):
    edges = [0, *(np.flatnonzero(classes[1:] != classes[:-1]) + 1), len(classes)]
    return ' '.join(f'{"STNO"[classes[a]]}{b-a}' for a, b in zip(edges, edges[1:]))


def traces(n, cuts):
    evidence = read(INPUTS / f'dixtral-torchrun-datapath-lsmix-{n}.json')
    arg, = [x for x in evidence['runtime']['torchrun_argv'] if x.startswith('training.output_dir=')]
    folder = Path(arg.split('=', 1)[1]).parent / 'records'
    pairs = {}
    text_control = {}
    if n == 1:
        for name, expected in read(INPUTS / 'dixtral-asr-reference-inputs-full.json')['batches'].items():
            raw = (ART / 'outputs/dixtral-asr-reference-control' / name).read_bytes()
            assert sha(raw) == expected
            receipt = json.loads(raw)
            start = receipt['start']
            ids = tuple(cut['id'] for cut in cuts[start:start+2])
            assert receipt['labels'][0] != receipt['labels'][1] and ids not in text_control
            text_control[ids] = receipt
        assert len(text_control) * 2 == len(cuts)
    steps = 0
    for rank in range(8):
        for event in lines(folder / f'rank-{rank}-steps.jsonl'):
            assert event['rank'] == rank
            gen = event['generate']
            assert set(gen['model_inputs']) == {'input_ids', 'attention_mask', 'input_features', 'stno_mask'}
            mask = gen['model_inputs']['stno_mask']
            assert mask['dtype'] == 'torch.float32' and mask == event['collated']['stno_mask']
            key = tuple(event['items'])
            if text_control:
                receipt = text_control[tuple(x.split(',')[0] for x in key)]
                assert event['collated']['labels']['sha256'] == receipt['labels'][0]
                assert all(receipt['unchanged'][k] == v['sha256'] for k, v in gen['model_inputs'].items())
            assert pairs.setdefault(key, mask) == mask
            steps += 1
    return pairs, steps, str(folder.relative_to(ART.resolve())), len(text_control)


def check_group(attempt, group, revision, commit):
    ref = attempt / 'reference.jsonl.gz'
    runtime = read(attempt / 'runtime.json')
    assert runtime['inputs'] == sha(ref.read_bytes()) and lines(ref) == group
    assert runtime['code'] == commit and runtime['checkpoint'] == revision
    assert runtime['device'] == 'cuda' and runtime['source_modified'] is False
    assert runtime['wave_or_mask_transform_sha256'] == sha((SRC / 'src/models/dicow/FDDT.py').read_bytes())
    assert runtime['packages']['torch'] == '2.10.0+cu128'
    config = yaml.load((attempt / 'hydra/.hydra/config.yaml').read_bytes(), Loader=yaml.CSafeLoader)
    data, training = config['data'], config['training']
    assert data['eval_cutsets'] == [str(ref.resolve())] and data['dev_cutsets'] == data['eval_cutsets']
    assert not data.get('use_diar', False) and not data.get('eval_diar_cutsets')
    assert training['decode_only'] and training['predict_with_generate'] and not training.get('train_for_qa', False)
    assert training['eval_metrics_list'] == ['cp_wer'] and data['eval_text_norm'] == 'whisper_nsf'
    assert training['generation_num_beams'] == 1 and training['per_device_eval_batch_size'] == 2
    assert '+decode=qa_ft' in yaml.safe_load((attempt / 'hydra/.hydra/overrides.yaml').read_bytes())
    table, = (attempt / 'decode').rglob('all_session_wer.csv')
    with table.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(group) == len({r['session_id'] for r in rows})
    return table.parent, {r['session_id']:r for r in rows}


def audit(n, commit):
    label = 'LibriSpeechMix 1 speaker' if n == 1 else f'LibriSpeechMix {n} speakers'
    protocol = read(INPUTS / 'dixtral-asr-protocol.json')
    spec = protocol['table_3'][label]
    manifest = ART / 'data/manifests' / spec['manifest']
    cuts = lines(manifest)
    assert len(cuts) == len({c['id'] for c in cuts}) == spec['cuts']
    origin_file = ART / f'data/dicow-mixture-metadata/librispeechmix/list/test-clean-{n}mix.jsonl'
    tree = read(ART / 'docs/librispeechmix-test-tree.json')
    blob, = [r for r in tree['files'] if r['path'] == 'list/' + origin_file.name]
    raw = origin_file.read_bytes()
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == blob['sha']
    origin = {Path(r['id']).name:r for r in lines(origin_file)}
    assert set(origin) == {c['id'] for c in cuts}
    pairs, steps, trace_path, text_checks = traces(n, cuts)
    folders = [ART / f'outputs/dixtral-asr-torch210-lsmix-{n}-{role}' for role in ['primary', 'independent']]
    scores = [read(f / 'score.json') for f in folders]
    assert all(s['manifest_sha256'] == sha(manifest.read_bytes()) == spec['cutset_sha256'] for s in scores)
    totals = Counter()
    table_rows = []
    pair_names, pair_masks = [], []
    last = 0
    for ga, gb in zip(scores[0]['groups'], scores[1]['groups'], strict=True):
        a, b = ga['start'], ga['stop']
        assert (a, b) == (gb['start'], gb['stop']) and a == last and a < b
        last = b
        group = cuts[a:b]
        (dir_a, ra), (dir_b, rb) = [check_group(f/g['attempt'], group, protocol['checkpoint_revision'], commit)
                                    for f, g in zip(folders, [ga, gb])]
        for cut in group:
            cut_id = cut['id']
            session = cut['recording']['id'] if 'recording' in cut else cut_id
            intervals, duration, classes = masks(cut, origin[cut_id])
            assert len(classes) == n
            speakers = sorted(intervals)
            timelines = []
            for spk in speakers:
                mask = classes[spk]
                timelines.append(runs(mask))
                # Apply the release collator layout [30-second chunk, channel, frame].
                pair_masks.append(np.eye(4, dtype='<f4')[mask].reshape(-1, 1500, 4).transpose(0, 2, 1))
                pair_names.append(f'{cut_id},{spk}')
                if len(pair_names) == 2:
                    tensor = np.concatenate(pair_masks)
                    recorded = pairs.pop(tuple(pair_names))
                    assert list(tensor.shape) == recorded['shape'] and sha(tensor.tobytes()) == recorded['sha256'], pair_names
                    totals['unique_mask_batches'] += 1
                    pair_masks.clear()
                    pair_names.clear()
            per_session = dir_a / 'wer' / session
            raw_files = []
            for name in ('ref.json', 'tcp_wer_hyp.json'):
                raw = (per_session / name).read_bytes()
                assert raw == (dir_b / 'wer' / session / name).read_bytes()
                decoded = json.loads(raw)
                assert len(decoded) == n and sorted(r['speaker'] for r in decoded) == speakers
                assert all(r['session_id'] == session for r in decoded)
                raw_files.append({r['speaker']:r for r in decoded})
            ref, hyp = raw_files
            for spk, (_, start, end) in intervals.items():
                assert (ref[spk]['start_time'], ref[spk]['end_time']) == (start, end)
            cost = {(s, h):Levenshtein.distance(ref[s]['words'].split(), hyp[h]['words'].split()) for s in speakers for h in speakers}
            errors = min(sum(cost[s,h] for s,h in zip(speakers, perm)) for perm in itertools.permutations(speakers))
            identity = sum(cost[s,s] for s in speakers)
            words = sum(len(r['words'].split()) for r in ref.values())
            row = ra[session]
            assert all(row[k] == rb[session][k] for k in row if k.startswith('cp_'))
            assert errors == int(row['cp_errors']) and words == int(row['cp_length'])
            assignment = dict(ast.literal_eval(row['cp_assignment']))
            assert sum(cost[s,assignment[s]] for s in speakers) == errors
            ins, dele, sub = (int(row['cp_' + k]) for k in ('insertions', 'deletions', 'substitutions'))
            assert ins + dele + sub == errors
            table_rows.append(dict(cut=cut_id, session=session, primary_attempt=ga['attempt'],
                                   independent_attempt=gb['attempt'], duration_s=duration,
                                   speakers='|'.join(speakers), sources='|'.join(intervals[s][0] for s in speakers),
                                   oracle_start_end_s='|'.join(f'{intervals[s][1]},{intervals[s][2]}' for s in speakers),
                                   stno_frame_runs='|'.join(timelines), ref_words=words, cp_errors=errors,
                                   cpWER_pct=round(100*errors/words, 6), ins=ins, dele=dele, sub=sub,
                                   assigned_hyp_speakers='|'.join(assignment[s] for s in speakers), identity_errors=identity))
            if len(table_rows) == 1 or cut_id == 'test-clean-3mix-2051':
                example = f'example-{n}mix.json' if len(table_rows) == 1 else f'{cut_id}.json'
                dump(OUT / example, dict(**table_rows[-1], normalized_reference=list(ref.values()),
                     decoded_hypothesis=list(hyp.values()), source_directory=str(per_session.relative_to(BASE)),
                     word_edits={s:[list(op) for op in Levenshtein.editops(ref[s]['words'].split(),
                                hyp[assignment[s]]['words'].split())] for s in speakers}))
            totals.update(recordings=1, ref_words=words, cp_errors=errors, nonzero_error_recordings=int(errors>0),
                          strictly_better_permutation=int(identity>errors), insertions=ins, deletions=dele, substitutions=sub)
    assert last == len(cuts) and not pairs and not pair_names
    assert len({r['session'] for r in table_rows}) == len(cuts)
    assert all((totals['cp_errors'], totals['ref_words']) == (s['cp_errors'], s['cp_length']) for s in scores)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=table_rows[0], delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(table_rows)
    (OUT / f'lsmix-{n}-recordings.tsv.gz').write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))
    return dict(**totals, cpWER_percent=100*totals['cp_errors']/totals['ref_words'], paper=spec['cpWER_percent'],
                groups_per_installation=len(scores[0]['groups']), trace_steps_including_padding=steps, trace_path=trace_path,
                text_substitution_receipts_matched=text_checks,
                manifest_sha256=sha(manifest.read_bytes()), origin_list_git_blob=blob['sha'], origin_commit=tree['commit'])


if __name__ == '__main__':
    commit = read(BASE / 'locks/sources.json')['dixtral']['commit']
    git = ['git', '--no-optional-locks', '-C', str(SRC)]
    assert subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() == commit
    subprocess.run(git + ['diff', '--quiet', 'HEAD', '--', 'src', 'configs'], check=True)
    limits = read(ART / 'models/dixtral/preprocessor_config.json')
    assert (limits['hop_length'], limits['n_samples'], limits['sampling_rate']) == (160, 480000, 16000)
    result = {f'lsmix-{n}':audit(n, commit) for n in (1, 2, 3)}
    dump(OUT / 'dixtral-summary.json', result)
