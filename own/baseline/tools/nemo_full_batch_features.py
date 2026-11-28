"""Nemotron features of every official test batch: default allocator against unified memory, and our 3000 against the card's value.

    python3 tools/nemo_full_batch_features.py RUN[@cu12|@cu13] [...]

`max_batch_dur` is read only by feature extraction (sortformer_diar_models.py: process_signal -> oom_safe_feature_extraction).
Every later stage runs on the full padded batch either way. The stored command of RUN runs through the official
e2e_diarize_speech.py, with RUN's manifest and its batches (same composition, order, padding, dtype and settings). A sitecustomize
hook replaces only test_batch. Each batch is moved to the GPU as the official test_batch moves it, and the unchanged official
process_signal runs:
- (A) with our max_batch_dur=3000;
- (B) with the card's value (the script default), wherever it fits. That is always under the unified-memory allocator, and
  under the default allocator only when the card's value does not split the batch.
Two passes, each its own process:
- `default`: PyTorch's own allocator;
- `managed`: the unified-memory allocator of tools/nemo_managed.py. Its smoke test has to pass first, and the pass counts only if
  the allocator's own call counters show that PyTorch allocated through it.
Per recording, each phase records the SHA-256 of the full feature row and of its valid frames, the feature length, the shape
and the dtype. The verdicts:
- `allocator_equivalent`: default and managed give identical hashes, lengths, shapes and dtypes for the same phase;
- `card_equals_3000`: (A) and (B) are identical under the same allocator.
Both passes run under tools/nemo_managed.run_monitored (host RAM, swap, migration, time guards). The hook exits before inference,
so no RTTM or score is written. Both GPU leases are taken.
Evidence: evidence/inputs/nemotron-full-batch-features-<RUN>-<STACK>.json.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemo_managed  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
HOOK = r'''
import ctypes, hashlib, json, os
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

OUT, CARD, OURS = os.environ['NEMO_FB_OUT'], float(os.environ['NEMO_FB_CARD']), float(os.environ['NEMO_FB_OURS'])
LIBRARY = os.environ.get('NEMO_MANAGED_ALLOC')
NM = ctypes.CDLL(LIBRARY) if LIBRARY else None


def reset():
    if NM:
        NM.nm_reset_peaks()
    elif torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak():
    if NM:
        out = (ctypes.c_size_t * 10)()
        NM.nm_stats(out)
        return dict(allocated_peak_gib=round(out[4] / 2**30, 3), managed_peak_gib=round(out[3] / 2**30, 3), malloc_calls=int(out[7]))
    if not torch.cuda.is_available():  # CPU dry run of this hook
        return dict(allocated_peak_gib=None)
    return dict(allocated_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def splits(lengths, limit, sample_rate, padded):
    """The sub-batches oom_safe_feature_extraction forms for LIMIT (the official loop; for the record and the fit decision)."""
    if not (limit > 0 and limit < len(lengths) * padded / sample_rate):
        return [[0, len(lengths)]]
    out, start = [], 0
    while start < len(lengths):
        end, local = start + 1, lengths[start]
        while end < len(lengths):
            candidate = max(local, lengths[end])
            if (end - start + 1) * candidate / sample_rate > limit:
                break
            local, end = candidate, end + 1
        out.append([start, end])
        start = end
    return out


def phase(self, audio, lengths, limit, ids):
    reset()
    self.max_batch_dur = limit
    features, feature_lengths = self.process_signal(audio_signal=audio, audio_signal_length=lengths)
    features, feature_lengths = features.cpu(), feature_lengths.cpu()
    rows = {uid: dict(full_sha256=digest(features[i]), valid_sha256=digest(features[i, :, : int(feature_lengths[i])]),
                      length=int(feature_lengths[i]), row_shape=list(features[i].shape))
            for i, uid in enumerate(ids)}
    return dict(dtype=str(features.dtype), shape=list(features.shape), memory=peak(), recordings=rows), features


def compare(self):
    sample_rate = self.preprocessor._cfg.sample_rate
    # test data is not shuffled (sortformer_diar_models.py: shuffle only when training), so item k of the loader is line k of the
    # manifest the loader reads: the script's presorted copy, test_ds.manifest_filepath
    with open(str(self._cfg.test_ds.manifest_filepath)) as stream:
        names = [os.path.splitext(os.path.basename(json.loads(line)['audio_filepath']))[0] for line in stream if line.strip()]
    result_manifest = str(self._cfg.test_ds.manifest_filepath)
    result = dict(card_max_batch_dur=CARD, ours_max_batch_dur=OURS, allocator='unified memory' if LIBRARY else 'PyTorch caching allocator',
                  batches=[])
    seen = 0
    with torch.no_grad():
        for index, batch in enumerate(self._test_dl):
            audio, lengths, *_ = batch
            ids = names[seen:seen + int(audio.shape[0])]
            assert len(ids) == audio.shape[0], 'the loader yielded more recordings than its manifest lists'
            padded = int(audio.shape[1])
            card_parts = splits(lengths.tolist(), CARD, sample_rate, padded)
            audio, lengths = audio.to(self.device), lengths.to(self.device)  # as the official test_batch
            entry = dict(batch=index, recording_ids=ids, sessions=int(audio.shape[0]), padded_samples=padded, sample_lengths=lengths.tolist(),
                         sub_batches_ours=splits(lengths.tolist(), OURS, sample_rate, padded), sub_batches_card=card_parts)
            entry['ours'], a = phase(self, audio, lengths, OURS, ids)
            if LIBRARY or card_parts == [[0, int(audio.shape[0])]]:
                entry['card'], b = phase(self, audio, lengths, CARD, ids)
                same = a.shape == b.shape
                entry['card_equals_3000'] = bool(same and torch.equal(a, b))
                entry['max_abs_difference'] = float((a.float() - b.float()).abs().max()) if same else None
                del b
            else:
                entry['card'] = None
                entry['card_skipped'] = 'the card value splits this batch; its STFT does not fit the GPU with the default allocator'
            del a
            seen += int(audio.shape[0])
            result['batches'].append(entry)
            print(json.dumps({k: v for k, v in entry.items() if k not in ('ours', 'card')}), flush=True)
    result['recordings'] = seen
    result['loader_manifest'] = result_manifest
    result['manifest_recordings'] = len(names)
    assert seen == len(names) > 0, f'the loader yielded {seen} recordings, its manifest lists {len(names)}'  # audit/notready T2
    with open(OUT, 'w') as stream:
        json.dump(result, stream, indent=1)
    os._exit(0)


SortformerEncLabelModel.test_batch = compare
'''


def card_default():
    """The script's own default for max_batch_dur (the card's command does not set it)."""
    script = (root/'src/nemotron/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py').read_text()
    value, = re.findall(r'^\s*max_batch_dur:\s*\w+\s*=\s*([\d.]+)', script, re.M)
    return float(value)


def smoke_passed(stack):
    path = base/'evidence/inputs'/f'nemotron-managed-allocator-smoke-{stack}.json'
    if not path.is_file():
        return False
    smoke = json.loads(path.read_bytes())
    return smoke.get('passed') is True and smoke['library'] == str(nemo_managed.library(stack))


def one_pass(run, stack, command, mode, ours):
    python = root/f'env/nemotron-official-{stack}/bin/python'
    work = root/'outputs'/f'nemo-full-batch-features-{run}-{stack}-{mode}'
    if work.exists():
        shutil.rmtree(work)
    hook = nemo_managed.install(work/'hook')
    (hook/'nemo_hook_main.py').write_text(HOOK)
    argv = [str(python), command[1]]
    for arg in command[2:]:
        key = arg.split('=', 1)[0]
        if key in ('out_rttm_dir', 'out_preds_tensors'):
            arg = f"{key}={work/('rttm' if key == 'out_rttm_dir' else 'predictions.pt')}"
        argv.append(arg)
    env = dict(os.environ, PYTHONPATH=str(hook), NEMO_HOOK_MAIN='nemo_hook_main', NEMO_FB_OUT=str(work/'result.json'),
               NEMO_FB_CARD=str(card_default()), NEMO_FB_OURS=str(ours), NEMO_MEMORY_STATS=str(work/'memory.json'),
               HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env.pop('NEMO_MANAGED_ALLOC', None)
    if mode == 'managed':
        env['NEMO_MANAGED_ALLOC'] = str(nemo_managed.library(stack))
    measured = nemo_managed.run_monitored(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *argv],
                                          work, env, work/'log.txt', time_limit_s=1800)
    out = dict(mode=mode, command=argv[2:], monitor=measured)
    if (work/'result.json').is_file():
        out['result'] = json.loads((work/'result.json').read_bytes())
    else:
        out['failed'] = True
        out['log_tail'] = (work/'log.txt').read_text()[-3000:]
    # os._exit in the hook skips atexit, so the allocator counters come from the hook's own phase records
    batches = out.get('result', {}).get('batches', [])
    if mode == 'managed':  # the allocator's own call counter, read inside the process after each phase
        calls = [b[p]['memory'].get('malloc_calls', 0) for b in batches for p in ('ours', 'card') if b.get(p)]
        out['allocator_active'] = bool(calls) and min(calls) > 0
    else:  # PyTorch's own allocator recorded every phase's allocations, and the hook saw no unified-memory library
        peaks = [b[p]['memory'].get('allocated_peak_gib', 0) for b in batches for p in ('ours', 'card') if b.get(p)]
        out['allocator_active'] = bool(peaks) and min(peaks) > 0 and out['result']['allocator'] == 'PyTorch caching allocator'
    return out


def combine(default, managed):
    """Per batch and recording: default against managed for each phase, and (A) against (B) within each pass.
    allocator_equivalent holds only if every batch has the same input in both passes, the 'ours' phase ran in both and is equal,
    and every 'card' phase that ran is covered: run in both passes and equal, or (where the card's batch does not fit the default
    allocator) run in the managed pass only and bitwise equal there to the allocator-checked 'ours' features of the same
    recordings (card_equals_3000 true). A card phase compared with nothing makes the allocator equivalence unproven (verifier
    re-audit 2026-11-28 23:18)."""
    rows = []
    for d, m in zip(default['result']['batches'], managed['result']['batches']):
        same_input = (d['recording_ids'], d['sessions'], d['padded_samples'], d['sample_lengths']) == \
            (m['recording_ids'], m['sessions'], m['padded_samples'], m['sample_lengths'])
        entry = dict(batch=d['batch'], same_batch=same_input)
        for phase in ('ours', 'card'):
            if d.get(phase) and m.get(phase):
                entry[f'{phase}_allocator_equivalent'] = bool(d[phase]['dtype'] == m[phase]['dtype'] and d[phase]['shape'] == m[phase]['shape']
                                                             and d[phase]['recordings'] == m[phase]['recordings'])
            elif d.get(phase) or m.get(phase):
                # ran in one pass only: covered only by a managed card phase equal to the allocator-checked 3000 features
                entry[f'{phase}_allocator_equivalent'] = bool(phase == 'card' and m.get(phase) and m.get('card_equals_3000') is True
                                                             and entry.get('ours_allocator_equivalent') is True)
        if not m.get('card'):  # the unified-memory pass always runs the card phase; without it nothing about the card is shown
            entry['card_allocator_equivalent'] = False
        entry['card_equals_3000_default'] = d.get('card_equals_3000')
        entry['card_equals_3000_managed'] = m.get('card_equals_3000')
        rows.append(entry)
    batches_equal = len(default['result']['batches']) == len(managed['result']['batches']) > 0
    return dict(batches=rows, same_batch_count=batches_equal,
                allocator_equivalent=bool(batches_equal and all(r['same_batch'] and r.get('ours_allocator_equivalent') is True for r in rows)
                                          and all(r.get('card_allocator_equivalent', True) is True for r in rows)),
                card_equals_3000=all(r['card_equals_3000_managed'] for r in rows) if rows else None)


for spec in sys.argv[1:]:
    run, _, stack = spec.partition('@')
    source = root/'outputs'/run
    command = json.loads((source/'command.json').read_bytes())
    stack = stack or Path(command[0]).parent.parent.name.removeprefix('nemotron-official-')
    ours = float(next(a.split('=', 1)[1] for a in command[2:] if a.startswith('max_batch_dur=')))
    evidence = base/'evidence/inputs'/f'nemotron-full-batch-features-{run}-{stack}.json'
    result = dict(run=run, stack=stack, card_max_batch_dur=card_default(), ours_max_batch_dur=ours,
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  allocator_source_sha256=hashlib.sha256(nemo_managed.SOURCE.read_bytes()).hexdigest())
    result['default'] = one_pass(run, stack, command, 'default', ours)
    if smoke_passed(stack):
        result['managed'] = one_pass(run, stack, command, 'managed', ours)
    else:
        result['managed'] = dict(skipped='the allocator smoke test has not passed for ' + stack)
    if 'result' in result['default'] and 'result' in result.get('managed', {}):
        result['comparison'] = combine(result['default'], result['managed'])
        result['allocator_active'] = result['default']['allocator_active'] and result['managed']['allocator_active']
        result['passed'] = bool(result['allocator_active'] and result['comparison']['allocator_equivalent'])
    else:
        result['passed'] = False
    evidence.write_text(json.dumps(result, indent=1)+'\n')
    print(spec, 'passed' if result['passed'] else 'NOT passed', 'allocator equivalent', result.get('comparison', {}).get('allocator_equivalent'),
          'card == 3000', result.get('comparison', {}).get('card_equals_3000'),
          'monitor', {m: (result[m].get('monitor', {}).get('wall_s'), result[m].get('monitor', {}).get('stopped_by_guard'),
                          result[m].get('monitor', {}).get('host_min_available_gib')) for m in ('default', 'managed')}, flush=True)
