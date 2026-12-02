"""Nemotron: the 16 GB compatibility patch (tools/nemotron_lean_frontend.py) against the UNMODIFIED official default path, end to end,
on inputs where the unmodified path fits in 16 GB. Registered in PROTOCOL.md ("Registered 2026-12-02 ...: Nemotron patch equivalence
vs unmodified default path (NEM)"). The caller holds the EXCLUSIVE GPU lease
(flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10 ...); this tool takes none.

    python3 tools/nemotron_equivalence_20261202.py run STACK CASE MODE      # GPU; MODE = default | patch
    python3 tools/nemotron_equivalence_20261202.py summarize                # CPU; scores, comparisons, evidence JSON
    python3 tools/nemotron_equivalence_20261202.py diff                     # CPU; official vs patched function bodies

Both modes run the official e2e_diarize_speech.py of NeMo 9b3fd80 in env/nemotron-official-<STACK> with the same argument list, the
same manifest and the same environment. The only difference: MODE=patch sets NEMOTRON_LEAN=1, which imports the patch (class-level
test_batch / process_signal / oom_safe_feature_extraction, and the featurizer INSTANCE's forward, which NeMo binds per instance in
features.py:429). A passive observer (both modes; it changes no value) records per test batch the SHA-256 of every recording's
features as the model receives them (process_signal's output, valid frames and whole padded row), the number of torch.stft calls
(the official featurizer calls torch.stft; the patch never does), the featurizer forward actually bound on the instance, the
implementation of process_signal/test_batch that ran, and the peak allocated GPU memory. Posteriors: the official script's
out_preds_tensors (written to /dev/shm, then stored zstd-compressed as predictions.pt.zst, which tools/nemo_compare_runs.py reads).
Outputs: .artifacts/outputs/nemotron-equivalence-20261202/<CASE>-<STACK>-<MODE>/.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemo_managed  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
OUT = root/'outputs/nemotron-equivalence-20261202'
SHM = Path('/dev/shm/nemotron-equivalence-20261202')
CLEAN = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
for _key in ('PYTHONPATH', 'NEMO_MANAGED_ALLOC', 'NEMO_HOOK_MAIN', 'NEMOTRON_LEAN', 'NEMOTRON_LEAN_SPY', 'NEMO_MEMORY_STATS',
             'NEMOTRON_EQ_MODE', 'NEMOTRON_EQ_OUT'):
    CLEAN.pop(_key, None)
GUARDS = dict(min_available_gib=10.0, max_swap_growth_gib=1.0)
# CASE -> stored source run (its command.json and audio.jsonl), recordings kept (None = all), whether max_batch_dur is removed
# (so the script default 36000 = the card's value applies). Subsets: the card composition's LAST sub-batch of the full condition
# (AMI SDM [12,16), AliMeeting Far [17,20) in duration-sorted order), whose feature tensor is the same in the full card run.
CASES = {
    'nsf-sc-30.4': dict(source='nemo-card-card-default-{stack}-nsf-sc-30.4', keep=None, drop_mbd=True),
    'nsf-sc-1.04': dict(source='nemo-card-card-default-{stack}-nsf-sc-1.04', keep=None, drop_mbd=True),
    'sdm-sub4-30.4': dict(source='nemo-official-{stack}-sdm-30.4', keep=['EN2002b', 'TS3003a', 'ES2004a', 'IS1009a'], drop_mbd=True),
    'sdm-sub4-0.32': dict(source='nemo-official-{stack}-sdm-0.32', keep=['EN2002b', 'TS3003a', 'ES2004a', 'IS1009a'], drop_mbd=True),
    'ali-far-sub3-30.4': dict(source='nemo-official-{stack}-ali-far-30.4', keep=['R8006_M8012', 'R8008_M8017', 'R8005_M8009'], drop_mbd=True),
    'sdm-3000-30.4': dict(source='nemo-official-{stack}-sdm-30.4', keep=None, drop_mbd=False),  # max_batch_dur=3000: split path
}
OBSERVER = r'''
"""Passive observer for tools/nemotron_equivalence_20261202.py (imported by sitecustomize through NEMO_HOOK_MAIN). Changes no value."""
import atexit, hashlib, json, os, sys
import torch
MODE = os.environ['NEMOTRON_EQ_MODE']
MAIN = os.getpid()
if MODE == 'patch':
    assert os.environ.get('NEMOTRON_LEAN') == '1'
    import nemotron_lean_frontend as lean  # installs the class-level patches at import (NEMOTRON_LEAN=1)
    assert lean.SPY.get('installed') is True
else:
    assert os.environ.get('NEMOTRON_LEAN') is None and 'nemotron_lean_frontend' not in sys.modules
    lean = None
from nemo.collections.asr.models import SortformerEncLabelModel

REC = dict(mode=MODE, pid=MAIN, torch=torch.__version__, cuda=torch.version.cuda, torch_stft_calls=0, batches=[], recording_ids=None)
_STFT = torch.stft


def _counted_stft(*args, **kwargs):  # the official FilterbankFeatures.stft resolves torch.stft at call time
    REC['torch_stft_calls'] += 1
    return _STFT(*args, **kwargs)


torch.stft = _counted_stft
_PROCESS = SortformerEncLabelModel.process_signal
_TEST = SortformerEncLabelModel.test_batch
REC['process_signal_impl'] = f'{_PROCESS.__module__}.{_PROCESS.__qualname__}'
REC['test_batch_impl'] = f'{_TEST.__module__}.{_TEST.__qualname__}'


def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def observed_process_signal(self, audio_signal, audio_signal_length):
    if REC['recording_ids'] is None:
        with open(str(self._cfg.test_ds.manifest_filepath)) as stream:  # the script's duration-sorted manifest = loader order
            REC['recording_ids'] = [os.path.splitext(os.path.basename(json.loads(l)['audio_filepath']))[0] for l in stream if l.strip()]
    stft_before = REC['torch_stft_calls']
    lean_before = {k: v for k, v in lean.SPY.items() if isinstance(v, int)} if lean else None
    n_sub = len(lean.SPY['sub_batches']) if lean else 0
    audio_device = str(audio_signal.device)
    feats, flen = _PROCESS(self, audio_signal=audio_signal, audio_signal_length=audio_signal_length)
    f, l = feats.detach().cpu(), flen.detach().cpu()
    fz = self.preprocessor.featurizer
    bound = fz.forward
    entry = dict(audio_shape=list(audio_signal.shape), audio_device_at_process_signal=audio_device, max_batch_dur=float(self.max_batch_dur),
                 feature_dtype=str(f.dtype), feature_shape=list(f.shape), torch_stft_calls=REC['torch_stft_calls'] - stft_before,
                 featurizer_forward_bound=getattr(getattr(bound, '__wrapped__', bound), '__qualname__', repr(bound)),
                 featurizer_forward_is_lean=bool(lean) and bound is getattr(fz, '_lean_forward', None),
                 peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_initialized() else None,
                 rows=[dict(length=int(l[i]), valid_sha256=digest(f[i, :, : int(l[i])]), full_sha256=digest(f[i]), row_shape=list(f[i].shape))
                       for i in range(f.shape[0])])
    if lean:
        entry['lean_counter_delta'] = {k: lean.SPY[k] - lean_before[k] for k in ('process_signal', 'oom_safe_feature_extraction',
                                       'featurizer_forward_lean', 'lean_stft', 'lean_power_sum', 'featurizer_forward_official')}
        entry['lean_sub_batches'] = lean.SPY['sub_batches'][n_sub:]
    REC['batches'].append(entry)
    return feats, flen


def observed_test_batch(self):
    REC['test_batch_calls'] = REC.get('test_batch_calls', 0) + 1
    return _TEST(self)


SortformerEncLabelModel.process_signal = observed_process_signal
SortformerEncLabelModel.test_batch = observed_test_batch


@atexit.register
def _write():
    if os.getpid() == MAIN and REC['batches']:  # compile-worker children import this too; they never ran a batch
        REC['peak_allocated_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_initialized() else None
        REC['peak_reserved_gib'] = round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_initialized() else None
        if lean:
            REC['lean_report'] = lean.report()
        with open(os.environ['NEMOTRON_EQ_OUT'], 'w') as stream:
            json.dump(REC, stream, indent=1)
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def python(stack):
    return root/f'env/nemotron-official-{stack}/bin/python'


def run(stack, case, mode):
    assert mode in ('default', 'patch') and case in CASES and stack in ('cu13', 'cu12')
    spec = CASES[case]
    source = root/'outputs'/spec['source'].format(stack=stack)
    command = json.loads((source/'command.json').read_bytes())
    dest = OUT/f'{case}-{stack}-{mode}'
    if dest.exists():  # an earlier attempt: moved aside, never deleted
        aside = OUT/'interrupted'/f'{dest.name}-{time.strftime("%Y%m%dT%H%M%S")}'
        aside.parent.mkdir(parents=True, exist_ok=True)
        dest.rename(aside)
    dest.mkdir(parents=True)
    rows = [json.loads(line) for line in (source/'audio.jsonl').read_text().splitlines()]
    if spec['keep']:
        rows = [r for r in rows if Path(r['audio_filepath']).stem in spec['keep']]
        assert sorted(Path(r['audio_filepath']).stem for r in rows) == sorted(spec['keep'])
    with (dest/'audio.jsonl').open('w') as stream:
        for row in rows:
            audio = Path(row['audio_filepath'])
            (dest/audio.name).symlink_to(os.path.realpath(audio))
            stream.write(json.dumps(dict(row, audio_filepath=str(dest/audio.name)))+'\n')
    shm = SHM/dest.name
    shm.mkdir(parents=True, exist_ok=True)
    argv = [str(python(stack)), command[1]]
    for arg in command[2:]:
        key = arg.split('=', 1)[0]
        if key == 'max_batch_dur' and spec['drop_mbd']:
            continue
        if key == 'dataset_manifest':
            arg = f'dataset_manifest={dest/"audio.jsonl"}'
        elif key == 'out_rttm_dir':
            arg = f'out_rttm_dir={dest/"rttm"}'
        elif key == 'out_preds_tensors':
            arg = f'out_preds_tensors={shm/"predictions.pt"}'
        argv.append(arg)
    assert any(a.startswith('out_preds_tensors=') for a in argv) and any(a.startswith('out_rttm_dir=') for a in argv)
    (dest/'command.json').write_text(json.dumps(argv, indent=2)+'\n')
    hook = nemo_managed.install(dest/'hook')
    (hook/'nemotron_equiv_observer.py').write_text(OBSERVER)
    env = dict(CLEAN, PYTHONPATH=str(hook), NEMO_HOOK_MAIN='nemotron_equiv_observer', NEMOTRON_EQ_MODE=mode,
               NEMOTRON_EQ_OUT=str(dest/'observer.json'), NEMO_MEMORY_STATS=str(dest/'memory.json'))
    if mode == 'patch':
        shutil.copyfile(base/'tools/nemotron_lean_frontend.py', hook/'nemotron_lean_frontend.py')
        env.update(NEMOTRON_LEAN='1', NEMOTRON_LEAN_SPY=str(dest/'lean-spy.json'))
    record = dict(stack=stack, case=case, mode=mode, source_run=source.name, recordings=len(rows), command=argv[2:], env={k: env[k] for k in (
        'PYTHONPATH', 'NEMO_HOOK_MAIN', 'NEMOTRON_EQ_MODE', 'PYTORCH_CUDA_ALLOC_CONF', 'OMP_NUM_THREADS') if k in env} | (
        dict(NEMOTRON_LEAN='1') if mode == 'patch' else {}), tool_sha256=sha(__file__), patch_sha256=sha(base/'tools/nemotron_lean_frontend.py'),
        started=time.strftime('%F %T'))
    record['monitor'] = nemo_managed.run_monitored(argv, dest, env, dest/'inference.log', time_limit_s=1500, **GUARDS)
    record['finished'] = time.strftime('%F %T')
    if (shm/'predictions.pt').is_file():
        subprocess.run(['zstd', '-q', '-3', '-f', str(shm/'predictions.pt'), '-o', str(dest/'predictions.pt.zst')], check=True)
        record['predictions_pt_sha256'] = sha(shm/'predictions.pt')
        (shm/'predictions.pt').unlink()  # temporary uncompressed copy in RAM; the lossless .zst is the stored output
    shm.rmdir()
    record['observer'] = (dest/'observer.json').is_file()
    (dest/'record.json').write_text(json.dumps(record, indent=1)+'\n')
    print(dest.name, json.dumps({k: record['monitor'].get(k) for k in ('exit_code', 'wall_s', 'stopped_by_guard', 'gpu_used_max_mib')}), flush=True)
    return record['monitor']['exit_code']


def score(stack, dest):
    done = subprocess.run([str(python(stack)), str(base/'recipes/nemo_score.py'), str(dest)], cwd=base,
                          env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    (dest/'score.log').write_text(done.stdout + done.stderr)
    return json.loads((dest/'score.json').read_bytes()) if (dest/'score.json').is_file() else None


def compare(stack, a, b, out):
    done = subprocess.run([str(python(stack)), str(base/'tools/nemo_compare_runs.py'), 'compare', str(a), str(b), '--json', str(out)],
                          env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    result = json.loads(out.read_bytes()) if out.is_file() else dict(identical=False, error=done.stderr[-2000:])
    return {k: v for k, v in result.items() if k != 'per_recording'} | dict(
        recordings_compared=len(result.get('per_recording', {})),
        per_recording_differences={u: dict(max_abs=r.get('max_abs'), decisions_changed=r.get('decisions_changed'))
                                   for u, r in result.get('per_recording', {}).items() if not r.get('bitwise')})


def feature_rows(observer):
    """recording id -> (valid_sha256, full_sha256, length) in loader order."""
    ids, out, i = observer['recording_ids'], {}, 0
    for b in observer['batches']:
        for r in b['rows']:
            out[ids[i]] = (r['valid_sha256'], r['full_sha256'], r['length'])
            i += 1
    assert i == len(ids)
    return out


def stored_lean_card_valid(stack, channel):
    """Valid-frame feature hashes of the 02:xx feature check (lean_card, official_3000, official_card) for the full condition."""
    path = OUT.parent/'nemotron-paperfaithful-20261202'/f'check-{stack}-{channel}'/'result.json'
    if not path.is_file():
        return {}
    out = {}
    for b in json.loads(path.read_bytes())['batches']:
        for name in ('lean_card', 'official_3000', 'official_card'):
            for uid, rec in ((b.get(name) or {}).get('recordings') or {}).items():
                out.setdefault(uid, {})[name] = rec['valid_sha256']
    return out


def summarize():
    pairs = []
    for case in CASES:
        for stack in ('cu13', 'cu12'):
            d, p = OUT/f'{case}-{stack}-default', OUT/f'{case}-{stack}-patch'
            if not (d/'record.json').is_file() or not (p/'record.json').is_file():
                continue
            rd, rp = json.loads((d/'record.json').read_bytes()), json.loads((p/'record.json').read_bytes())
            entry = dict(case=case, stack=stack, default_exit=rd['monitor']['exit_code'], patch_exit=rp['monitor']['exit_code'],
                         wall_s=[rd['monitor']['wall_s'], rp['monitor']['wall_s']])
            if rd['monitor']['exit_code'] or rp['monitor']['exit_code']:
                pairs.append(entry | dict(error='a run failed'))
                continue
            od, op = json.loads((d/'observer.json').read_bytes()), json.loads((p/'observer.json').read_bytes())
            fd, fp = feature_rows(od), feature_rows(op)
            entry['features'] = dict(recordings=len(fd), same_ids_same_order=list(fd) == list(fp),
                                     valid_equal=sum(fd[u][0] == fp[u][0] for u in fd), full_padded_equal=sum(fd[u][1] == fp[u][1] for u in fd),
                                     lengths_equal=all(fd[u][2] == fp[u][2] for u in fd),
                                     batch_shapes_equal=[b['feature_shape'] for b in od['batches']] == [b['feature_shape'] for b in op['batches']],
                                     dtypes=sorted({b['feature_dtype'] for b in od['batches'] + op['batches']}))
            channel = 'sdm' if case.startswith('sdm') else 'ali-far' if case.startswith('ali-far') else 'nsf-sc'
            stored = stored_lean_card_valid(stack, channel)
            if stored:  # the default run's features against the 02:xx whole-condition check (valid frames)
                link = {}
                for name in ('lean_card', 'official_3000', 'official_card'):
                    have = [u for u in fd if name in stored.get(u, {})]
                    if have:
                        link[f'default_equals_check_{name}'] = f'{sum(fd[u][0] == stored[u][name] for u in have)}/{len(have)}'
                entry['features']['against_0207_check'] = link
            entry['spy'] = dict(
                default=dict(process_signal_impl=od['process_signal_impl'], test_batch_impl=od['test_batch_impl'], torch_stft_calls=od['torch_stft_calls'],
                             featurizer_forward_bound=sorted({b['featurizer_forward_bound'] for b in od['batches']}),
                             any_lean=any(b['featurizer_forward_is_lean'] for b in od['batches']), audio_devices=sorted({b['audio_device_at_process_signal'] for b in od['batches']}),
                             max_batch_dur=sorted({b['max_batch_dur'] for b in od['batches']}), peak_allocated_gib=od['peak_allocated_gib']),
                patch=dict(process_signal_impl=op['process_signal_impl'], test_batch_impl=op['test_batch_impl'], torch_stft_calls=op['torch_stft_calls'],
                           featurizer_forward_bound=sorted({b['featurizer_forward_bound'] for b in op['batches']}),
                           all_lean=all(b['featurizer_forward_is_lean'] for b in op['batches']), audio_devices=sorted({b['audio_device_at_process_signal'] for b in op['batches']}),
                           max_batch_dur=sorted({b['max_batch_dur'] for b in op['batches']}), peak_allocated_gib=op['peak_allocated_gib'],
                           lean_counters={k: op['lean_report'][k] for k in ('test_batch', 'process_signal', 'oom_safe_feature_extraction',
                                          'featurizer_forward_lean', 'lean_stft', 'lean_power_sum', 'featurizer_forward_official')},
                           sub_batches=[s['sub_batch'] for s in op['lean_report']['sub_batches'] if 'sub_batch' in s],
                           fft_input_shapes=[s['fft_input_shape'] for s in op['lean_report']['sub_batches'] if 'fft_input_shape' in s],
                           patched_code_ran=op['lean_report']['patched_code_ran'], patch_sha256=op['lean_report']['patch_sha256']))
            s = entry['spy']
            entry['spy_ok'] = bool(s['default']['torch_stft_calls'] > 0 and not s['default']['any_lean'] and s['default']['audio_devices'] == ['cuda:0']
                                   and 'nemotron_lean_frontend' not in s['default']['process_signal_impl']
                                   and s['patch']['torch_stft_calls'] == 0 and s['patch']['all_lean'] and s['patch']['patched_code_ran']
                                   and s['patch']['lean_counters']['featurizer_forward_official'] == 0 and s['patch']['lean_counters']['test_batch'] == 1
                                   and s['patch']['audio_devices'] == ['cpu'] and 'lean_process_signal' in s['patch']['process_signal_impl'])
            entry['score_default'], entry['score_patch'] = score(stack, d), score(stack, p)
            entry['posteriors_rttm'] = compare(stack, d, p, OUT/f'compare-{case}-{stack}-default-vs-patch.json')
            stored_run = root/'outputs'/CASES[case]['source'].format(stack=stack)
            if CASES[case]['keep'] is None:  # the new default run against the stored run of the same command (observer is passive)
                entry['default_vs_stored'] = compare(stack, stored_run, d, OUT/f'compare-{case}-{stack}-stored-vs-default.json')
            entry['der_equal_bitwise'] = bool(entry['score_default'] and entry['score_patch'] and entry['score_default'] == entry['score_patch'])
            entry['equivalent'] = bool(entry['features']['valid_equal'] == entry['features']['full_padded_equal'] == len(fd) and entry['features']['same_ids_same_order']
                                       and entry['posteriors_rttm'].get('identical') and entry['der_equal_bitwise'] and entry['spy_ok'])
            pairs.append(entry)
    evidence = dict(registered='PROTOCOL.md "Registered 2026-12-02 ...: Nemotron patch equivalence vs unmodified default path (NEM)"',
                    tool_sha256=sha(__file__), patch_sha256=sha(base/'tools/nemotron_lean_frontend.py'), pairs=pairs,
                    all_equivalent=bool(pairs) and all(p.get('equivalent') for p in pairs))
    target = OUT/'equivalence-summary.json'
    target.write_text(json.dumps(evidence, indent=1)+'\n')
    for p in pairs:
        print(p['case'], p['stack'], 'EQUIVALENT' if p.get('equivalent') else 'NOT EQUIVALENT', json.dumps(p.get('features')), p.get('spy_ok'),
              (p.get('score_default') or {}).get('DER_percent'), (p.get('score_patch') or {}).get('DER_percent'),
              (p.get('posteriors_rttm') or {}).get('identical'), (p.get('default_vs_stored') or {}).get('identical'))
    return 0 if evidence['all_equivalent'] else 1


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    action, *rest = sys.argv[1:]
    sys.exit({'run': lambda *a: run(*a), 'summarize': summarize}[action](*rest))
