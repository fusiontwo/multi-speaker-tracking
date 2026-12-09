"""Free generation on the complete local development roster, with and without the spatial projector."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / 'final-20261206/gemma'
SPECS = HERE.parents[1] / '.artifacts/outputs/phasecoder-llm-20261202/data/specs-val.jsonl'
TASKS = {2000: ('T1',), 5000: ('T2',), 8000: ('T1', 'T4'), 11000: ('T1', 'T2', 'T3', 'T4')}
MODES = ('native', 'zero_projected')
LIMIT = 1024
EOT = 106


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def roster(scenes, step):
    rows = [(sid, qi, q) for sid, scene in sorted(scenes.items()) for qi, q in enumerate(scene['qa'])
            if q['task'] in TASKS[step]]
    if Counter(q['task'] for _, _, q in rows) != {task: 32 for task in TASKS[step]}:
        raise ValueError('Development roster differs from the stored 32 questions per task')
    return rows


def reference(sid, qi, q, step, digest, mode):
    return dict(id=sid, qa=qi, task=q['task'], category=q['category'], reference=q['answer'],
                step=step, checkpoint=digest, mode=mode)


def tensor_digest(tensor):
    import torch
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return dict(dtype=str(tensor.dtype), shape=list(tensor.shape), sha256=hashlib.sha256(raw).hexdigest())


def check_reply(row):
    if not isinstance(row['prediction'], str) or not isinstance(row['ended'], bool):
        raise ValueError('Malformed generated answer')
    if 'ids' in row:
        ids = row['ids']
        if not (0 < len(ids) <= LIMIT and all(type(token) is int for token in ids)):
            raise ValueError('Unexpected generated token count or type')
        if row['ended'] != (ids[-1] == EOT) or EOT in ids[:-1] or (not row['ended'] and len(ids) != LIMIT):
            raise ValueError('Generation ended before its declared stop condition')
    elif not (row['ended'] and row['task'] == 'T1' and 't1_control_sha256' in row):
        raise ValueError('Only a previously terminated native or zero T1 control may be reused')


def evaluate(store, step, ck, fusion, acoustic, tokens, generate_reply, seal, should_stop):
    """Called inside the original checkpoint owner's GPU lease, after base.eval()."""
    import torch
    from gemma_t1_controls import archive_checkpoint
    digest = archive_checkpoint(ck, step)
    folder = ck.parent / f'full-development-{step}'
    folder.mkdir(exist_ok=True)
    marker = folder/'complete.json'
    if marker.exists():
        existing = read(marker)
        assert existing['checkpoint'] == digest and existing['specs_sha256'] == sha(SPECS)
        return
    rows = roster(store.scenes, step)
    receipts = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for sid, qi, q in rows:
            spatial = store.spatial(sid)[None].cuda()
            audio = acoustic(store, sid)
            prompt, _ = tokens(q, q['answer'])
            inputs = {k: tensor_digest(v) for k, v in zip(
                ('spatial', 'audio_features', 'audio_mask', 'prompt'), (spatial, *audio, prompt), strict=True)}
            for mode in MODES:
                if should_stop():
                    raise SystemExit(75)
                path = folder/f'{sid}-{qi}-{mode}.json'
                expected = dict(**reference(sid, qi, q, step, digest, mode), inputs=inputs)
                if path.exists():
                    row = read(path)
                    if any(row[k] != v for k, v in expected.items()):
                        raise ValueError(f'Saved input or checkpoint changed at {path}')
                else:
                    original = ck.parent/f't1-controls-{step}'/f'{sid}.json'
                    prior = read(original) if q['task'] == 'T1' and original.is_file() else None
                    if prior and prior['predictions'][mode]['ended']:
                        assert (prior['id'], prior['qi'], prior['reference'], prior['checkpoint']) == (
                            sid, qi, q['answer'], digest)
                        reply = prior['predictions'][mode]
                        row = dict(**expected, prediction=reply['text'], ended=True, t1_control_sha256=sha(original))
                    else:
                        hook = (fusion.proj.register_forward_hook(lambda module, args, out: torch.zeros_like(out))
                                if mode == 'zero_projected' else nullcontext())
                        with hook:
                            reply = generate_reply(prompt, spatial, audio, limit=LIMIT, save_ids=True)
                        row = dict(**expected, prediction=reply['text'], ended=reply['ended'], ids=reply['ids'])
                    check_reply(row)
                    seal(path, row)
                check_reply(row)
                receipts[path.name] = sha(path)
    seal(marker, dict(step=step, checkpoint=digest, specs_sha256=sha(SPECS), limit=LIMIT, eot=EOT,
                      rows=receipts))


def targeted_transcripts(scenes, rows):
    from gemma_development import independent
    from gemma_t4_targets import physical_t4_target

    totals = {}
    for row in rows:
        scene = scenes[row['id']]
        question = scene['qa'][row['qa']]
        index = physical_t4_target(scene, question)
        assert index == question['target_source'] and row['reference'] == question['answer']
        audible = {i: source['text'] for i, source in enumerate(scene['sources']) if not source['dropped']}
        expected = 'none' if index is None else '[' + audible[index] + ']'
        assert row['reference'] == expected
        group = 'none' if index is None else f'source_{index + 1}'
        counts = totals.setdefault(group, Counter())
        pred = independent.normalise(independent.t4_hyp(row['prediction']))
        ref = independent.normalise(independent.t4_hyp(expected))
        counts['questions'] += 1
        counts['reference_words'] += len(ref)
        counts['word_errors'] += independent.edit_distance(ref, pred)
        if row['prediction'].strip() == 'none':
            counts['literal_none'] += 1
        elif index is not None and pred == ref:
            counts['exact_target_transcript'] += 1
        elif any(pred == independent.normalise(t) for i, t in audible.items() if i != index):
            counts['exact_other_audible_transcript'] += 1
        else:
            counts['other_reply'] += 1
    return {key: dict(value) for key, value in totals.items()}


def summarize(scenes, step, digest, predictions):
    # Both scorers run in their registered environments, independent of the training process.
    sys.path.insert(0, str(HERE))
    from gemma_development import task_fields, transcription
    sys.path.insert(0, str(HERE.parent/'completion-20261203/gemma'))
    from panel_scores import score_pair
    expected = roster(scenes, step)
    result = dict(step=step, checkpoint=digest, specs_sha256=sha(SPECS), split='val',
                  input='original dry mono', questions=len(expected), modes={}, changed={})
    for mode in MODES:
        rows = [predictions[sid, qi, mode] for sid, qi, _ in expected]
        tasks = {}
        for (sid, qi, q), row in zip(expected, rows, strict=True):
            assert all(row[k] == v for k, v in reference(sid, qi, q, step, digest, mode).items())
        for task in TASKS[step]:
            selected = [r for r in rows if r['task'] == task]
            panel = [dict(reference=[r['reference']], generated=[dict(text=r['prediction'], ended=r['ended'])])
                     for r in selected]
            tasks[task] = dict(questions=len(selected), ended=sum(r['ended'] for r in selected),
                               fields=task_fields(task, panel), exact_text=sum(
                                   r['reference'].strip() == r['prediction'].strip() for r in selected))
            if task in ('T1', 'T3'):
                by_count = {}
                for row, pair in zip(selected, panel, strict=True):
                    audible = sum(not source['dropped'] for source in scenes[row['id']]['sources'])
                    by_count.setdefault(str(audible), []).append(pair)
                tasks[task]['fields_by_audible_speakers'] = {
                    count: task_fields(task, group) for count, group in sorted(by_count.items())}
                assert sum(r['six_fields_expected'] for r in tasks[task]['fields_by_audible_speakers'].values()) == len(panel)
            if task in ('T3', 'T4'):
                tasks[task]['transcription'] = transcription(task, panel)
            if task == 'T4':
                tasks[task]['transcription_by_requested_source'] = targeted_transcripts(scenes, selected)
        result['modes'][mode] = dict(registered_scores=score_pair(rows, scenes), tasks=tasks)
    for task in TASKS[step]:
        result['changed'][task] = sum(predictions[sid, qi, 'native']['prediction'] !=
                                      predictions[sid, qi, 'zero_projected']['prediction']
                                      for sid, qi, q in expected if q['task'] == task)
    return result


def verify(step):
    scenes = {row['id']: row for row in map(json.loads, SPECS.read_text().splitlines())}
    digest = sha(TRAIN/'checkpoints'/f't1-first-{step:05d}.pt')
    predictions = {}
    if step == 2000:
        # CPU replay on original decoded answers, including their original 160-token limit.
        for sid, qi, q in roster(scenes, step):
            row = read(TRAIN/'t1-controls-2000'/f'{sid}.json')
            assert (row['id'], row['qi'], row['reference'], row['checkpoint']) == (sid, qi, q['answer'], digest)
            for mode in MODES:
                reply = row['predictions'][mode]
                predictions[sid, qi, mode] = dict(**reference(sid, qi, q, step, digest, mode),
                                                  prediction=reply['text'], ended=reply['ended'])
    else:
        folder = TRAIN/f'full-development-{step}'
        marker = read(folder/'complete.json')
        assert (marker['checkpoint'], marker['step'], marker['specs_sha256'], marker['limit'], marker['eot']) == (
            digest, step, sha(SPECS), LIMIT, EOT)
        for sid, qi, q in roster(scenes, step):
            for mode in MODES:
                path = folder/f'{sid}-{qi}-{mode}.json'
                assert sha(path) == marker['rows'][path.name]
                row = read(path)
                check_reply(row)
                if 't1_control_sha256' in row:
                    source = TRAIN/f't1-controls-{step}'/f'{sid}.json'
                    assert sha(source) == row['t1_control_sha256']
                    prior = read(source)
                    assert prior['checkpoint'] == digest and prior['predictions'][mode] == dict(
                        text=row['prediction'], ended=True)
                predictions[sid, qi, mode] = row
            assert predictions[sid, qi, 'native']['inputs'] == predictions[sid, qi, 'zero_projected']['inputs']
        assert len(marker['rows']) == len(predictions)
    result = summarize(scenes, step, digest, predictions)
    result['max_new_tokens'] = 160 if step == 2000 else LIMIT
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=TASKS, type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.step)
    pending = args.output.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    pending.replace(args.output)
