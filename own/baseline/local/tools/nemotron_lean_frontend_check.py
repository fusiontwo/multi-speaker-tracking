"""Feature-level equivalence of the 16 GB compatibility patch (tools/nemotron_lean_frontend.py) on whole conditions.

    python3 tools/nemotron_lean_frontend_check.py STACK CHANNEL [OUT_DIR]

Runs the official e2e_diarize_speech.py of NeMo 9b3fd80 in env/nemotron-official-<STACK> with the stored command of
outputs/nemo-official-<STACK>-<CHANNEL>-30.4 (or the cu13 run when that stack has none; features do not depend on latency), so the
loader, manifest order, batch composition and padding are the scored run's. A sitecustomize hook (tools/nemo_managed.py) replaces
only test_batch; for every official test batch it computes the features four ways, each starting from the loader's host batch:
  official_3000  unmodified process_signal (audio moved to the GPU as test_batch does), max_batch_dur 3000 (the scored runs)
  lean_3000      patched path, max_batch_dur 3000
  lean_card      patched path, max_batch_dur 36000 (the card's default, e2e_diarize_speech.py:111)
  official_card  unmodified path at 36000, only where the card's value does not split the batch (NOTSOFAR-1; elsewhere its STFT
                 needs ~21.5 GiB and is not attempted)
Recorded per recording: SHA-256 of the full feature row and of its valid frames (the digest of tools/nemo_full_batch_features.py),
length, shape, dtype; per phase the peak allocated GPU memory and the call counters of the patch (lean phases must run the patched
featurizer and never the official one; official phases the reverse). Comparisons: torch.equal in the process, and the hashes
against the stored records (evidence/inputs/nemotron-full-batch-features-nemo-official-cu13-<CHANNEL>-30.4-<STACK>.json: the
default pass's 3000 features and, where present, the unified-memory pass's official card features).
Writes OUT_DIR/check-<STACK>-<CHANNEL>/result.json and evidence.json. The hook exits before inference; nothing is scored.
The caller holds the GPU leases (flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10 ...); this tool takes none.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemo_managed  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
CARD = 36000.0
OURS = 3000.0
HOOK = r'''
import hashlib, json, os, sys
import torch
import nemotron_lean_frontend as lean
from nemo.collections.asr.models import SortformerEncLabelModel

OUT, CARD, OURS = os.environ['NEMO_LC_OUT'], float(os.environ['NEMO_LC_CARD']), float(os.environ['NEMO_LC_OURS'])


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def splits(lengths, limit, sample_rate, padded):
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


COUNTERS = ('featurizer_forward_lean', 'lean_stft', 'lean_power_sum', 'featurizer_forward_official', 'process_signal', 'oom_safe_feature_extraction')


CUDA = torch.cuda.is_available()


def peak(kind='allocated'):
    if not CUDA:
        return None
    return round((torch.cuda.max_memory_allocated() if kind == 'allocated' else torch.cuda.max_memory_reserved()) / 2**30, 3)


def phase(self, name, audio_host, lengths_host, ids):
    if CUDA:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    before = {k: lean.SPY[k] for k in COUNTERS}
    n_sub = len(lean.SPY['sub_batches'])
    record = dict(phase=name)
    try:
        lengths = lengths_host.to(self.device)
        if name.startswith('official'):
            self.max_batch_dur = OURS if name.endswith('3000') else CARD
            lean.use_featurizer(self.preprocessor.featurizer, lean=False)
            audio = audio_host.to(self.device)  # as the official test_batch
            feats, flen = lean.OFFICIAL_PROCESS_SIGNAL(self, audio_signal=audio, audio_signal_length=lengths)
            del audio
        else:
            self.max_batch_dur = OURS if name.endswith('3000') else CARD
            feats, flen = lean.lean_process_signal(self, audio_signal=audio_host, audio_signal_length=lengths)
        feats, flen = feats.cpu(), flen.cpu()
    except torch.OutOfMemoryError as error:
        record.update(oom=str(error)[:600], peak_allocated_gib=peak())
        return record, None
    finally:
        lean.use_featurizer(self.preprocessor.featurizer, lean=False)
    record.update(dtype=str(feats.dtype), shape=list(feats.shape), peak_allocated_gib=peak(), peak_reserved_gib=peak('reserved'),
                  counters={k: lean.SPY[k] - before[k] for k in COUNTERS}, fft_calls=[s for s in lean.SPY['sub_batches'][n_sub:] if 'fft_input_shape' in s],
                  recordings={uid: dict(full_sha256=digest(feats[i]), valid_sha256=digest(feats[i, :, : int(flen[i])]), length=int(flen[i]),
                                        row_shape=list(feats[i].shape)) for i, uid in enumerate(ids)})
    c = record['counters']
    record['patched_code_ran'] = (c['featurizer_forward_lean'] > 0 and c['lean_stft'] == c['featurizer_forward_lean'] == c['lean_power_sum']
                                 and c['featurizer_forward_official'] == 0)
    record['official_code_ran'] = c['featurizer_forward_official'] > 0 and c['featurizer_forward_lean'] == 0 and c['lean_stft'] == 0 and c['lean_power_sum'] == 0
    return record, (feats, flen)


def compare(self):
    sample_rate = self.preprocessor._cfg.sample_rate
    with open(str(self._cfg.test_ds.manifest_filepath)) as stream:
        names = [os.path.splitext(os.path.basename(json.loads(line)['audio_filepath']))[0] for line in stream if line.strip()]
    result = dict(card_max_batch_dur=CARD, ours_max_batch_dur=OURS, torch=torch.__version__, cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(0) if CUDA else 'cpu',
                  total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30 if CUDA else None,
                  patch_sha256=lean.SPY['patch_sha256'], alloc_conf=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), batches=[])
    seen = 0
    with torch.no_grad():
        for index, batch in enumerate(self._test_dl):
            audio, lengths, *_ = batch
            ids = names[seen:seen + int(audio.shape[0])]
            assert len(ids) == audio.shape[0]
            padded = int(audio.shape[1])
            entry = dict(batch=index, recording_ids=ids, sessions=int(audio.shape[0]), padded_samples=padded, sample_lengths=lengths.tolist(),
                         sub_batches_ours=splits(lengths.tolist(), OURS, sample_rate, padded),
                         sub_batches_card=splits(lengths.tolist(), CARD, sample_rate, padded))
            tensors = {}
            names_run = ['official_3000', 'lean_3000', 'lean_card']
            if entry['sub_batches_card'] == [[0, int(audio.shape[0])]]:
                names_run.append('official_card')
            for name in names_run:
                entry[name], tensors[name] = phase(self, name, audio, lengths, ids)
                print(name, json.dumps({k: v for k, v in entry[name].items() if k not in ('recordings',)}), flush=True)
            def same(a, b):
                if tensors.get(a) is None or tensors.get(b) is None:
                    return None
                (fa, la), (fb, lb) = tensors[a], tensors[b]
                return bool(fa.dtype == fb.dtype and fa.shape == fb.shape and torch.equal(fa, fb) and torch.equal(la, lb))
            entry['equal'] = {f'{a}=={b}': same(a, b) for a, b in [('lean_3000', 'official_3000'), ('lean_card', 'official_card'),
                                                                     ('lean_card', 'official_3000'), ('official_card', 'official_3000')]}
            if tensors.get('lean_card') is not None and tensors.get('official_3000') is not None and not entry['equal']['lean_card==official_3000']:
                (fa, _), (fb, _) = tensors['lean_card'], tensors['official_3000']
                if fa.shape == fb.shape:
                    diff = (fa.float() - fb.float()).abs()
                    entry['lean_card_vs_official_3000_max_abs'] = float(diff.max())
                    entry['lean_card_vs_official_3000_elements_differing'] = int((diff > 0).sum())
            print('equal', json.dumps(entry['equal']), flush=True)
            del tensors
            seen += int(audio.shape[0])
            result['batches'].append(entry)
    result['recordings'] = seen
    result['manifest_recordings'] = len(names)
    result['spy'] = lean.report()
    assert seen == len(names) > 0
    with open(OUT, 'w') as stream:
        json.dump(result, stream, indent=1)
    sys.stdout.flush()
    os._exit(0)


SortformerEncLabelModel.test_batch = compare
'''


def stored_features(stack, channel):
    path = base/'evidence/inputs'/f'nemotron-full-batch-features-nemo-official-cu13-{channel}-30.4-{stack}.json'
    if not path.is_file():
        return None, None, None
    data = json.loads(path.read_bytes())
    ours, card = {}, {}
    for mode in ('default', 'managed'):
        for b in (data.get(mode, {}).get('result') or {}).get('batches', []):
            if b.get('ours'):
                ours.setdefault(mode, {}).update(b['ours']['recordings'])
            if b.get('card') and b['card'].get('recordings'):
                card.setdefault(mode, {}).update(b['card']['recordings'])
    return str(path.relative_to(base)), ours, card


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stack', choices=('cu13', 'cu12'))
    parser.add_argument('channel')
    parser.add_argument('--out', type=Path, default=root/'outputs/nemotron-paperfaithful-20261202')
    parser.add_argument('--source', type=Path, help='dry runs only: another run folder (command.json, audio.jsonl)')
    parser.add_argument('--dry-run-limits', type=float, nargs=2, metavar=('OURS', 'CARD'), help='dry runs only (CPU)')
    args = parser.parse_args()
    stack, channel, out_root = args.stack, args.channel, args.out
    source = root/'outputs'/f'nemo-official-{stack}-{channel}-30.4'
    if not (source/'command.json').is_file():
        source = root/'outputs'/f'nemo-official-cu13-{channel}-30.4'
    ours, card = (args.dry_run_limits if args.dry_run_limits else (OURS, CARD))
    if args.source:
        source = args.source
    command = json.loads((source/'command.json').read_bytes())
    python = root/f'env/nemotron-official-{stack}/bin/python'
    work = out_root/f'check-{stack}-{channel}'
    if work.exists():  # an earlier attempt of this track: moved aside, never deleted
        import time
        aside = out_root/'interrupted'/f'{work.name}-{time.strftime("%Y%m%dT%H%M%S")}'
        aside.parent.mkdir(parents=True, exist_ok=True)
        work.rename(aside)
        print('moved an earlier attempt aside:', aside, flush=True)
    hook = nemo_managed.install(work/'hook')
    (hook/'nemotron_lean_check_hook.py').write_text(HOOK)
    shutil.copyfile(base/'tools/nemotron_lean_frontend.py', hook/'nemotron_lean_frontend.py')
    argv = [str(python), command[1]]
    for arg in command[2:]:
        key = arg.split('=', 1)[0]
        if key in ('out_rttm_dir', 'out_preds_tensors'):
            arg = f"{key}={work/('rttm' if key == 'out_rttm_dir' else 'predictions.pt')}"
        argv.append(arg)
    env = dict(os.environ, PYTHONPATH=str(hook), NEMO_HOOK_MAIN='nemotron_lean_check_hook', NEMO_LC_OUT=str(work/'result.json'),
               NEMO_LC_CARD=str(card), NEMO_LC_OURS=str(ours), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    for key in ('NEMO_MANAGED_ALLOC', 'NEMOTRON_LEAN', 'NEMO_MEMORY_STATS'):
        env.pop(key, None)
    monitor = nemo_managed.run_monitored(argv, work, env, work/'log.txt', time_limit_s=1800, min_available_gib=10.0, max_swap_growth_gib=1.0)
    evidence = dict(stack=stack, channel=channel, source_run=source.name, command=argv[2:], monitor=monitor, limits=dict(ours=ours, card=card),
                    dry_run=bool(args.source or args.dry_run_limits),
                    tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    patch_sha256=hashlib.sha256((base/'tools/nemotron_lean_frontend.py').read_bytes()).hexdigest())
    if not (work/'result.json').is_file():
        evidence.update(failed=True, log_tail=(work/'log.txt').read_text()[-4000:])
    else:
        result = json.loads((work/'result.json').read_bytes())
        stored_path, stored_ours, stored_card = stored_features(stack, channel)
        rows = {}
        for b in result['batches']:
            for uid in b['recording_ids']:
                row = {}
                for name in ('official_3000', 'lean_3000', 'lean_card', 'official_card'):
                    rec = (b.get(name) or {}).get('recordings', {}).get(uid)
                    row[name] = rec['full_sha256'] if rec else None
                row['stored_3000_default'] = (stored_ours.get('default') or {}).get(uid, {}).get('full_sha256') if stored_ours else None
                row['stored_card_managed'] = (stored_card.get('managed') or {}).get(uid, {}).get('full_sha256') if stored_card else None
                rows[uid] = row

        def all_equal(a, b):
            pairs = [(r[a], r[b]) for r in rows.values()]
            if not pairs or any(x is None or y is None for x, y in pairs):
                return None
            return all(x == y for x, y in pairs)

        phases = [b.get(n) for b in result['batches'] for n in ('official_3000', 'lean_3000', 'lean_card', 'official_card') if b.get(n)]
        verdict = dict(
            recordings=len(rows),
            lean_3000_equals_official_3000=all_equal('lean_3000', 'official_3000'),
            lean_card_equals_official_card=all_equal('lean_card', 'official_card'),
            lean_card_equals_official_3000=all_equal('lean_card', 'official_3000'),
            official_card_equals_official_3000=all_equal('official_card', 'official_3000'),
            official_3000_equals_stored_3000=all_equal('official_3000', 'stored_3000_default'),
            lean_card_equals_stored_official_card=all_equal('lean_card', 'stored_card_managed'),
            lean_phases_ran_patched_code=all(p.get('patched_code_ran') for b in result['batches'] for n, p in b.items()
                                             if n in ('lean_3000', 'lean_card') and isinstance(p, dict)),
            official_phases_ran_official_code=all(p.get('official_code_ran') for b in result['batches'] for n, p in b.items()
                                                  if n in ('official_3000', 'official_card') and isinstance(p, dict)),
            any_oom=any('oom' in p for p in phases),
            lean_card_peak_allocated_gib=max((b['lean_card'].get('peak_allocated_gib') or 0) for b in result['batches'] if b.get('lean_card')),
            official_3000_peak_allocated_gib=max((b['official_3000'].get('peak_allocated_gib') or 0) for b in result['batches'] if b.get('official_3000')),
            card_sub_batches=[b['sub_batches_card'] for b in result['batches']],
            lean_card_fft_shapes=[c['fft_input_shape'] for b in result['batches'] if b.get('lean_card') for c in b['lean_card'].get('fft_calls', [])])
        # The patch is valid for this stack and condition when it reproduces the official path wherever that runs here.
        checks = [verdict['lean_3000_equals_official_3000'], verdict['lean_phases_ran_patched_code'], verdict['official_phases_ran_official_code'],
                  not verdict['any_oom']]
        for optional in ('lean_card_equals_official_card', 'lean_card_equals_stored_official_card'):
            if verdict[optional] is not None:
                checks.append(verdict[optional])
        verdict['patch_valid'] = all(c is True for c in checks)
        evidence.update(stored_record=stored_path, verdict=verdict, per_recording=rows, result_sha256=hashlib.sha256((work/'result.json').read_bytes()).hexdigest())
    (work/'evidence.json').write_text(json.dumps(evidence, indent=1)+'\n')
    print(stack, channel, json.dumps(evidence.get('verdict') or {'failed': True}), 'monitor',
          {k: monitor.get(k) for k in ('exit_code', 'wall_s', 'stopped_by_guard', 'host_min_available_gib', 'gpu_used_max_mib')}, flush=True)
    return 0 if evidence.get('verdict', {}).get('patch_valid') else 1


if __name__ == '__main__':
    sys.exit(main())
