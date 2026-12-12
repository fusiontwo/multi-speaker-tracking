"""Nemotron paper-faithful track (2026-12-02): GPU runs and records. Registered in PROTOCOL.md ("Registered 2026-12-02 ...:
Nemotron paper-faithful track"). Every GPU subcommand is launched by recipes/nemotron_paperfaithful_20261202_gpu.sh inside
`flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10`; this tool takes no GPU lease itself.

    python3 tools/nemotron_paperfaithful_20261202.py lean-e2e STACK CHANNEL LATENCY
        The card's argument set (max_batch_dur removed, so the script default 36000 applies) through the official
        e2e_diarize_speech.py with the 16 GB compatibility patch (tools/nemotron_lean_frontend.py, NEMOTRON_LEAN=1), on the stored
        manifest of nemo-official-<STACK>-<CHANNEL>-<LATENCY> (cu13's where that stack has none). Scored with recipes/nemo_score.py,
        compared exactly with the stored max_batch_dur=3000 run (tools/nemo_compare_runs.py) where one exists for STACK.
    python3 tools/nemotron_paperfaithful_20261202.py card-default STACK nsf-mhm LATENCY
        The card's literal argument set, unpatched (NOTSOFAR-1 batches are never split by 36000, so it fits: ~9.1 GiB), on the
        manifest recipes/nemotron.py builds for nsf-mhm (checked row by row against the 2026-11-26 run's manifest).
    python3 tools/nemotron_paperfaithful_20261202.py trackb STACK CHANNEL LATENCY
        tools/run_nemo_latencies.py's call (recipes/nemotron.py ... --feature-budget 3000) into this track's folder.
    python3 tools/nemotron_paperfaithful_20261202.py timing STACK LATENCY
        audit/nemotron-research-path-20261130/scripts/single_stream_timing.py (unchanged) with STACK's interpreter, IS1009a.
Outputs: .artifacts/outputs/nemotron-paperfaithful-20261202/<name>/ with record.json.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemo_managed  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
OUT = root/'outputs/nemotron-paperfaithful-20261202'
SCRIPT = root/'src/nemotron/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py'
MODEL = root/'models/nemotron/Nemotron-3-Diarization.nemo'
LAT = {'30.4': (40, 340, 40, 300), '1.04': (264, 9, 4, 222), '0.64': (264, 6, 2, 222), '0.32': (264, 3, 1, 222)}  # recipes/nemotron.py:57
CLEAN = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
for _key in ('PYTHONPATH', 'NEMO_MANAGED_ALLOC', 'NEMO_HOOK_MAIN', 'NEMOTRON_LEAN', 'NEMOTRON_LEAN_SPY', 'NEMO_MEMORY_STATS'):
    CLEAN.pop(_key, None)
GUARDS = dict(min_available_gib=10.0, max_swap_growth_gib=1.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def python(stack):
    return root/f'env/nemotron-official-{stack}/bin/python'


def fresh(dest):
    """A new output folder; an existing one (an earlier attempt of this track) is moved aside, never deleted."""
    if dest.exists():
        aside = OUT/'interrupted'/f'{dest.name}-{time.strftime("%Y%m%dT%H%M%S")}'
        aside.parent.mkdir(parents=True, exist_ok=True)
        dest.rename(aside)
        print('moved an earlier attempt aside:', aside, flush=True)
    dest.mkdir(parents=True)


def profile(log_text):
    """The official InferenceProfiler lines (sortformer_utils.py: log_summary)."""
    out = {}
    m = re.search(r'Inference profile: audio=([\d.]+)s, model_forward=([\d.]+)s \(RTF=([\d.]+), ([\d.]+)x realtime\), '
                  r'preprocessor=([\d.]+)s .*?main_inference=([\d.]+)s .*?calls=(\d+)', log_text)
    if m:
        out.update(audio_s=float(m[1]), model_forward_s=float(m[2]), rtf=float(m[3]), rtfx=float(m[4]), preprocessor_s=float(m[5]),
                   main_inference_s=float(m[6]), forward_calls=int(m[7]))
    m = re.search(r'Streaming step profile: total=([\d.]+)s, calls=(\d+), per_call=([\d.]+)ms', log_text)
    if m:
        out.update(streaming_steps_s=float(m[1]), streaming_steps=int(m[2]), step_ms_batch=float(m[3]))
    return out


def score(stack, dest):
    done = subprocess.run([str(python(stack)), str(base/'recipes/nemo_score.py'), str(dest)], cwd=base,
                          env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    (dest/'score.log').write_text(done.stdout + done.stderr)
    return json.loads((dest/'score.json').read_bytes()) if done.returncode == 0 and (dest/'score.json').is_file() else None


def compare(stack, a, b, out):
    done = subprocess.run([str(python(stack)), str(base/'tools/nemo_compare_runs.py'), 'compare', str(a), str(b), '--json', str(out)],
                          env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    result = json.loads(out.read_bytes()) if out.is_file() else dict(identical=False, error=done.stderr[-2000:])
    return {k: v for k, v in result.items() if k != 'per_recording'} | dict(per_recording_differences={
        u: dict(max_abs=r['max_abs'], decisions_changed=r['decisions_changed']) for u, r in result.get('per_recording', {}).items() if not r['bitwise']})


def link_manifest(rows, dest):
    with (dest/'audio.jsonl').open('w') as stream:
        for row in rows:
            audio = Path(row['audio_filepath'])
            assert audio.exists(), audio
            (dest/audio.name).symlink_to(os.path.realpath(audio))
            stream.write(json.dumps(dict(row, audio_filepath=str(dest/audio.name)))+'\n')


def finish(dest, record):
    (dest/'record.json').write_text(json.dumps(record, indent=1)+'\n')
    print(dest.name, 'PASSED' if record.get('passed') else 'NOT PASSED',
          json.dumps({k: record.get(k) for k in ('score', 'identical_to_stored', 'lean_card_composition', 'profile')}, default=str)[:900], flush=True)
    return 0 if record.get('passed') else 1


def lean_e2e(stack, channel, latency):
    source = root/'outputs'/f'nemo-official-{stack}-{channel}-{latency}'
    stored = source if (source/'score.json').is_file() else None
    if not (source/'command.json').is_file():
        source = root/'outputs'/f'nemo-official-cu13-{channel}-{latency}'
    command = json.loads((source/'command.json').read_bytes())
    dest = OUT/(f'card-lean-{stack}-{channel}-{latency}' + (f'-{os.environ["NEMOTRON_PF_SUFFIX"]}' if os.environ.get('NEMOTRON_PF_SUFFIX') else ''))
    fresh(dest)
    link_manifest([json.loads(line) for line in (source/'audio.jsonl').read_text().splitlines()], dest)
    hook = nemo_managed.install(dest/'hook')
    shutil.copyfile(base/'tools/nemotron_lean_frontend.py', hook/'nemotron_lean_frontend.py')
    argv = [str(python(stack)), command[1]] + [a.replace(str(source), str(dest)) for a in command[2:] if not a.startswith('max_batch_dur=')]
    assert not any(a.startswith('max_batch_dur=') for a in argv)
    (dest/'command.json').write_text(json.dumps(argv, indent=2)+'\n')
    env = dict(CLEAN, PYTHONPATH=str(hook), NEMO_HOOK_MAIN='nemotron_lean_frontend', NEMOTRON_LEAN='1',
               NEMOTRON_LEAN_SPY=str(dest/'lean-spy.json'), NEMO_MEMORY_STATS=str(dest/'memory.json'))
    reference_s = (source/'score.json').stat().st_mtime - (source/'command.json').stat().st_mtime if (source/'score.json').is_file() else 600
    record = dict(kind='lean-e2e', stack=stack, channel=channel, latency=latency, source_run=source.name, stored_run=stored.name if stored else None,
                  command=argv[2:], patch_sha256=sha(base/'tools/nemotron_lean_frontend.py'), tool_sha256=sha(__file__),
                  hook_patch_sha256=sha(hook/'nemotron_lean_frontend.py'))
    record['monitor'] = nemo_managed.run_monitored(argv, dest, env, dest/'inference.log', time_limit_s=900 + 5 * reference_s, **GUARDS)
    log_text = (dest/'inference.log').read_text(errors='replace')
    record['profile'] = profile(log_text)
    record['memory'] = json.loads((dest/'memory.json').read_bytes()) if (dest/'memory.json').is_file() else None
    record['spy'] = json.loads((dest/'lean-spy.json').read_bytes()) if (dest/'lean-spy.json').is_file() else None
    if record['monitor']['exit_code'] != 0 or record['monitor']['stopped_by_guard']:
        record['log_tail'] = log_text[-4000:]
        return finish(dest, dict(record, passed=False))
    record['score'] = score(stack, dest)
    spy = record['spy'] or {}
    ffts = [s['fft_input_shape'] for s in spy.get('sub_batches', []) if 'fft_input_shape' in s]
    record['lean_card_composition'] = dict(fft_input_shapes=ffts, sub_batches=[s['sub_batch'] for s in spy.get('sub_batches', []) if 'sub_batch' in s],
                                           patched_code_ran=spy.get('patched_code_ran'), official_featurizer_calls=spy.get('featurizer_forward_official'),
                                           test_batch_calls=spy.get('test_batch'), process_signal_calls=spy.get('process_signal'))
    if stored:
        record['against_stored'] = compare(stack, stored, dest, dest/'compare-stored.json')
        record['identical_to_stored'] = bool(record['against_stored'].get('identical'))
    record['passed'] = bool(record['score'] and spy.get('patched_code_ran') and spy.get('featurizer_forward_official') == 0
                            and spy.get('test_batch', 0) > 0 and record['memory'] and record['memory'].get('allocator_active'))
    return finish(dest, record)


def nsf_mhm_rows(dest):
    """recipes/nemotron.py's manifest for nsf-mhm (rows of data/nemotron-eval/mhm.json, symlink per session, whole recording)."""
    rows = [r for r in json.loads((root/'data/nemotron-eval/mhm.json').read_text()) if r['condition'] == 'nsf-mhm']
    assert len(rows) == 160
    out = []
    for row in rows:
        source = root/'data/ami'/row['file']  # absolute in the manifest, so this is row['file'] (as in recipes/nemotron.py)
        wav = dest/(row['session']+source.suffix)
        ref = Path(row['ref'])
        assert ref.is_file() and source.is_file()
        out.append((wav, source, dict(audio_filepath=str(wav), offset=0, duration=row['frames']/16000, rttm_filepath=str(ref), text='-', label='infer')))
    return out


def card_default_mhm(stack, latency):
    dest = OUT/f'card-default-{stack}-nsf-mhm-{latency}'
    fresh(dest)
    rows = nsf_mhm_rows(dest)
    with (dest/'audio.jsonl').open('w') as stream:
        for wav, source, row in rows:
            wav.symlink_to(source)
            stream.write(json.dumps(row)+'\n')
    # the same input definition as the 2026-11-26 runs (torch 2.8.0): manifests equal row by row with paths reduced to file names
    earlier = root/'outputs'/f'nemo-nsf-mhm-{latency}'/'audio.jsonl'
    def reduced(path):
        return [dict(json.loads(l), audio_filepath=Path(json.loads(l)['audio_filepath']).name) for l in path.read_text().splitlines()]
    manifest_check = dict(earlier=str(earlier), equal=earlier.is_file() and reduced(earlier) == reduced(dest/'audio.jsonl'))
    fifo, chunk, right, update = LAT[latency]
    argv = [str(python(stack)), str(SCRIPT), 'model_path='+str(MODEL), 'dataset_manifest='+str(dest/'audio.jsonl'), 'batch_size=32', 'collar=0',
            'ignore_overlap=false', 'precision=bf16', 'compile_encoder=false', 'chunk_left_context=0', 'spkcache_len=264', f'chunk_len={chunk}',
            f'chunk_right_context={right}', f'fifo_len={fifo}', f'spkcache_update_period={update}', 'out_rttm_dir='+str(dest/'rttm'),
            'out_preds_tensors='+str(dest/'predictions.pt')]
    (dest/'command.json').write_text(json.dumps(argv, indent=2)+'\n')
    hook = nemo_managed.install(dest/'hook')  # memory statistics only (no allocator, no patch)
    env = dict(CLEAN, PYTHONPATH=str(hook), NEMO_MEMORY_STATS=str(dest/'memory.json'))
    record = dict(kind='card-default', stack=stack, channel='nsf-mhm', latency=latency, command=argv[2:], manifest_check=manifest_check,
                  tool_sha256=sha(__file__))
    if not manifest_check['equal']:
        return finish(dest, dict(record, passed=False, error='manifest differs from the earlier nsf-mhm run'))
    record['monitor'] = nemo_managed.run_monitored(argv, dest, env, dest/'inference.log', time_limit_s=3600, **GUARDS)
    log_text = (dest/'inference.log').read_text(errors='replace')
    record['profile'] = profile(log_text)
    record['memory'] = json.loads((dest/'memory.json').read_bytes()) if (dest/'memory.json').is_file() else None
    if record['monitor']['exit_code'] != 0 or record['monitor']['stopped_by_guard']:
        record['log_tail'] = log_text[-4000:]
        return finish(dest, dict(record, passed=False))
    record['score'] = score(stack, dest)
    record['passed'] = bool(record['score'] and record['memory'] and record['memory'].get('allocator_active'))
    return finish(dest, record)


def trackb(stack, channel, latency):
    dest = OUT/f'trackb-{stack}-{channel}-{latency}'
    if dest.exists():
        fresh(dest)
        dest.rmdir()  # recipes/nemotron.py creates the folder itself (exist_ok=False)
    record = dict(kind='trackb', stack=stack, channel=channel, latency=latency, tool_sha256=sha(__file__),
                  call=[str(python(stack)), str(base/'recipes/nemotron.py'), channel, str(dest), '--latency', latency, '--feature-budget', '3000'])
    log = OUT/f'trackb-{stack}-{channel}-{latency}.log'
    env = dict(CLEAN)
    env.pop('PYTORCH_CUDA_ALLOC_CONF')  # tools/run_nemo_latencies.py's environment: os.environ + the three variables below
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF'):
        env['PYTORCH_CUDA_ALLOC_CONF'] = os.environ['PYTORCH_CUDA_ALLOC_CONF']
    record['monitor'] = nemo_managed.run_monitored(record['call'], base, env, log, time_limit_s=3600, **GUARDS)
    log_text = log.read_text(errors='replace')
    record['profile'] = profile(log_text)
    if record['monitor']['exit_code'] != 0 or record['monitor']['stopped_by_guard']:
        record['log_tail'] = log_text[-4000:]
        dest.mkdir(exist_ok=True)
        return finish(dest, dict(record, passed=False))
    rows = [json.loads(line) for line in (dest/'audio.jsonl').read_text().splitlines()]
    assert len(rows) == (20 if channel.startswith('ali') else 160 if channel.startswith('nsf') else 16)
    assert {Path(r['audio_filepath']).stem for r in rows} == {p.stem for p in (dest/'rttm').glob('*.rttm')}
    record['score'] = score(stack, dest)
    twin = root/'outputs'/f'nemo-official-cu13-{channel}-{latency}'
    record['manifest_equal_to_cu13_run'] = ([dict(json.loads(l), audio_filepath=Path(json.loads(l)['audio_filepath']).name) for l in (dest/'audio.jsonl').read_text().splitlines()]
                                            == [dict(json.loads(l), audio_filepath=Path(json.loads(l)['audio_filepath']).name) for l in (twin/'audio.jsonl').read_text().splitlines()])
    record['passed'] = bool(record['score'] and record['manifest_equal_to_cu13_run'])
    return finish(dest, record)


def timing(stack, latency):
    dest = OUT/f'timing-{stack}-{latency}'
    if dest.exists():
        fresh(dest)
        dest.rmdir()  # the timing script creates it (exist_ok=False)
    script = base/'audit/nemotron-research-path-20261130/scripts/single_stream_timing.py'
    limit = {'30.4': 120, '1.04': 200, '0.64': 240, '0.32': 300}[latency]
    env = dict(CLEAN, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    env.pop('PYTORCH_CUDA_ALLOC_CONF')  # as the 2026-11-30 cu13 timings (run_timing_queue.sh)
    log = OUT/f'timing-{stack}-{latency}.log'
    with log.open('w') as stream:
        done = subprocess.run(['timeout', str(limit), str(python(stack)), '-I', str(script), str(dest), latency, 'IS1009a'], env=env,
                              stdout=stream, stderr=subprocess.STDOUT)
    record = dict(kind='timing', stack=stack, latency=latency, exit_code=done.returncode, script_sha256=sha(script))
    if (dest/'timing.json').is_file():
        t = json.loads((dest/'timing.json').read_bytes())
        record['timing'] = {k: v for k, v in t.items() if k != 'step_times_ms'}
    record['passed'] = done.returncode == 0 and 'timing' in record
    (OUT/f'timing-{stack}-{latency}.json').write_text(json.dumps(record, indent=1)+'\n')
    print(dest.name, record['passed'], json.dumps(record.get('timing', {}).get('step_ms'))[:300], flush=True)
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    action, *rest = sys.argv[1:]
    sys.exit({'lean-e2e': lean_e2e, 'card-default': lambda s, c, l: card_default_mhm(s, l), 'trackb': trackb, 'timing': timing}[action](*rest))
