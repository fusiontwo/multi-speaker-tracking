"""Nemotron: the model card's command run end to end on this 16 GB GPU, with controls, gates and resource guards.

    python3 tools/nemo_card_full_runs.py STACK:CHANNEL:LATENCY[:MODE] [...]
    e.g. cu13:sdm:30.4:control-default cu13:sdm:30.4:control-managed cu13:nsf-sc:30.4:card-default cu13:sdm:30.4

Every run executes the official e2e_diarize_speech.py with the stored command of the scored run
nemo-official-<STACK>-<CHANNEL>-<LATENCY>. Where no STACK run exists, the cu13 run's command and manifest are used, run by the
STACK's own environment. The same manifest, batch composition, order, padding, dtype and inference settings are used, and no
model code is replaced. MODE:
- control-default  stored command (max_batch_dur=3000), PyTorch's allocator. Must reproduce the scored run exactly; this tests
                   the measurement hook and the comparison end to end.
- control-managed  stored command, unified-memory allocator (tools/nemo_managed.py). Must reproduce the scored run and
                   control-default exactly, with the allocator's call counters proving it was in use.
- card-default     the card's argument set (max_batch_dur removed, so the script default applies; chunk_left_context=0 stays
                   because the tensor export needs it), PyTorch's allocator. Only possible where the card's value never splits a
                   test batch (NOTSOFAR-1).
- card-managed     the card's argument set, unified-memory allocator.
- (none)           the card's argument set: card-default where it fits, otherwise card-managed.
Gates, read from the evidence files so that they hold across invocations:
- every unified-memory run needs a passed allocator smoke test for its stack;
- every card run needs the stack's control-default. A card-managed run also needs its control-managed and the stack's feature-level
  allocator equivalence on AMI SDM (tools/nemo_full_batch_features.py);
- apart from the representative runs, every card run needs the representative of its kind to have passed: card-managed
  needs cu13:sdm:30.4, card-default needs cu13:nsf-sc:30.4.
"Passed" means exit 0, no resource guard triggered, a score written, the allocator proven active and, for controls, identical
outputs. Comparisons use tools/nemo_compare_runs.py, which self-tests first: recording IDs and order, settings, manifest,
per-recording shape, dtype, range and SHA-256 of the whole tensor, and the RTTM hashes.
Resources come from tools/nemo_managed.run_monitored: host MemAvailable >= 6 GiB, swap growth <= 1 GiB and a time limit, plus
RAM, swap, migration, PCIe and GPU-memory measurements. The time limit is 45 min for the representatives. For the other runs it
is 15 min + 5 x the stored run's duration, + 2 x the representative's measured extra time for unified-memory runs.
Writes outputs/nemo-card-<MODE>-<STACK>-<CHANNEL>-<LATENCY>/ and evidence/inputs/nemotron-card-<MODE>-<STACK>-<CHANNEL>-<LATENCY>.json.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemo_managed  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'
CARD_DEFAULT = 36000.0  # e2e_diarize_speech.py DiarizationConfig.max_batch_dur
REPRESENTATIVE = {'card-managed': ('cu13', 'sdm', '30.4'), 'card-default': ('cu13', 'nsf-sc', '30.4')}
CLEAN = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')  # the scored runs' environment
CLEAN.pop('PYTHONPATH', None)
CLEAN.pop('NEMO_MANAGED_ALLOC', None)


def stored_run(stack, channel, latency):
    return root/'outputs'/f'nemo-official-{stack}-{channel}-{latency}'


def source_run(stack, channel, latency):
    stored = stored_run(stack, channel, latency)
    return stored if (stored/'command.json').is_file() else stored_run('cu13', channel, latency)


def reference_seconds(stack, channel, latency):
    """Duration of the scored run: command.json written at its start, score.json at its end."""
    run = source_run(stack, channel, latency)
    return (run/'score.json').stat().st_mtime - (run/'command.json').stat().st_mtime


def splits_at_card(source):
    """Would the card's value split any test batch (batch_size from the command, durations presorted, longest first)?"""
    command = json.loads((source/'command.json').read_bytes())
    batch = int(next(a.split('=', 1)[1] for a in command[2:] if a.startswith('batch_size=')))
    durations = sorted((json.loads(line)['duration'] for line in (source/'audio.jsonl').read_text().splitlines()), reverse=True)
    return any(len(durations[i:i + batch]) * max(durations[i:i + batch]) > CARD_DEFAULT for i in range(0, len(durations), batch))


def record(mode, stack, channel, latency):
    path = evidence/f'nemotron-card-{mode}-{stack}-{channel}-{latency}.json'
    return json.loads(path.read_bytes()) if path.is_file() else None


def passed(mode, stack, channel, latency):
    r = record(mode, stack, channel, latency)
    return bool(r and r.get('passed'))


def smoke_passed(stack):
    path = evidence/f'nemotron-managed-allocator-smoke-{stack}.json'
    if not path.is_file():
        return False
    smoke = json.loads(path.read_bytes())
    return smoke.get('passed') is True and smoke['library'] == str(nemo_managed.library(stack))


def compare(stack, a, b, out):
    python = root/f'env/nemotron-official-{stack}/bin/python'
    done = subprocess.run([str(python), str(base/'tools/nemo_compare_runs.py'), 'compare', str(a), str(b), '--json', str(out)],
                          env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    result = json.loads(out.read_bytes()) if out.is_file() else dict(identical=False, error=done.stderr[-2000:])
    return {k: v for k, v in result.items() if k != 'per_recording'} | dict(per_recording_differences={
        u: dict(max_abs=r['max_abs'], decisions_changed=r['decisions_changed']) for u, r in result.get('per_recording', {}).items() if not r['bitwise']})


def gate(mode, stack, channel, latency):
    """None if the run may start, otherwise the reason it may not."""
    managed = mode in ('control-managed', 'card-managed')
    if managed and not smoke_passed(stack):
        return f'the unified-memory allocator smoke test has not passed for {stack}'
    if mode.startswith('card'):
        if not passed('control-default', stack, 'sdm', '30.4'):
            return f'the {stack} control-default run has not passed'
        if managed and not passed('control-managed', stack, 'sdm', '30.4'):
            return f'the {stack} control-managed run has not passed'
        features = evidence/f'nemotron-full-batch-features-nemo-official-cu13-sdm-30.4-{stack}.json'
        if managed and not (features.is_file() and json.loads(features.read_bytes()).get('passed')):
            return f'the {stack} feature-level allocator equivalence (tools/nemo_full_batch_features.py) has not passed'
        rep = REPRESENTATIVE[mode]
        if (stack, channel, latency) != rep and not passed(mode, *rep):
            return f'the representative {mode} run {":".join(rep)} has not passed'
    return None


def time_limit(mode, stack, channel, latency):
    if mode.startswith('card') and (stack, channel, latency) == REPRESENTATIVE[mode]:
        return 2700
    limit = 900 + 5 * reference_seconds(stack, channel, latency)
    rep = record('card-managed', *REPRESENTATIVE['card-managed'])
    if mode == 'card-managed' and rep and rep.get('passed'):
        limit += 2 * max(0.0, rep['monitor']['wall_s'] - rep['reference_seconds'])
    return limit


def run(spec):
    stack, channel, latency, *rest = spec.split(':')
    source = source_run(stack, channel, latency)
    mode = rest[0] if rest else ('card-managed' if splits_at_card(source) else 'card-default')
    assert mode in ('control-default', 'control-managed', 'card-default', 'card-managed'), mode
    result = dict(spec=spec, mode=mode, stack=stack, channel=channel, latency=latency, source_run=source.name,
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  allocator_source_sha256=hashlib.sha256(nemo_managed.SOURCE.read_bytes()).hexdigest(),
                  compare_tool_sha256=hashlib.sha256((base/'tools/nemo_compare_runs.py').read_bytes()).hexdigest())
    blocked = gate(mode, stack, channel, latency)
    if blocked:
        return dict(result, skipped=blocked, passed=False)
    if mode == 'card-default' and splits_at_card(source):
        return dict(result, skipped="the card's value splits a test batch here; its STFT does not fit the GPU with PyTorch's allocator", passed=False)
    managed = mode.endswith('managed')
    command = json.loads((source/'command.json').read_bytes())
    python = root/f'env/nemotron-official-{stack}/bin/python'
    dest = root/'outputs'/f'nemo-card-{mode}-{stack}-{channel}-{latency}'
    if dest.exists():
        shutil.rmtree(dest)
    hook = nemo_managed.install(dest/'hook')
    # every audio file the manifest names, whatever its extension (AliMeeting uses .flac; audit/notready/FINDINGS.md T1)
    with (dest/'audio.jsonl').open('w') as stream:
        for line in (source/'audio.jsonl').read_text().splitlines():
            row = json.loads(line)
            audio = Path(row['audio_filepath'])
            assert audio.exists(), audio
            (dest/audio.name).symlink_to(os.path.realpath(audio))
            row['audio_filepath'] = str(dest/audio.name)
            stream.write(json.dumps(row)+'\n')
    keep_batch_dur = mode.startswith('control')
    argv = [str(python), command[1]] + [a.replace(str(source), str(dest)) for a in command[2:]
                                        if keep_batch_dur or not a.startswith('max_batch_dur=')]
    (dest/'command.json').write_text(json.dumps(argv, indent=2)+'\n')
    env = dict(CLEAN, PYTHONPATH=str(hook), NEMO_MEMORY_STATS=str(dest/'memory.json'))
    if managed:
        env['NEMO_MANAGED_ALLOC'] = str(nemo_managed.library(stack))
    limit = time_limit(mode, stack, channel, latency)
    result.update(command=argv[2:], allocator='unified memory' if managed else 'PyTorch caching allocator',
                  reference_seconds=round(reference_seconds(stack, channel, latency), 1))
    result['monitor'] = nemo_managed.run_monitored(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *argv],
                                                   dest, env, root/'logs'/f'{dest.name}.log', time_limit_s=limit)
    result['slowdown'] = round(result['monitor']['wall_s'] / max(result['reference_seconds'], 1), 2)
    result['memory'] = json.loads((dest/'memory.json').read_bytes()) if (dest/'memory.json').is_file() else None
    result['allocator_active'] = bool(result['memory'] and result['memory'].get('allocator_active')
                                      and (result['memory'].get('library') is not None) == managed)
    if result['monitor']['exit_code'] != 0 or result['monitor']['stopped_by_guard'] or not result['memory']:
        result['log_tail'] = (root/'logs'/f'{dest.name}.log').read_text()[-3000:]
        return dict(result, passed=False)
    scored = subprocess.run([str(python), str(base/'recipes/nemo_score.py'), str(dest)], cwd=base, env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''),
                            capture_output=True, text=True)
    result['score'] = json.loads((dest/'score.json').read_bytes()) if scored.returncode == 0 and (dest/'score.json').is_file() else None
    stored = stored_run(stack, channel, latency)
    if (stored/'score.json').is_file():
        result['stored_score'] = json.loads((stored/'score.json').read_bytes())
        result['against_stored'] = compare(stack, stored, dest, dest/'compare-stored.json')
    ok = bool(result['score'] and result['allocator_active'])
    if mode.startswith('control'):
        ok &= bool(result.get('against_stored', {}).get('identical'))
        if mode == 'control-managed':
            twin = root/'outputs'/f'nemo-card-control-default-{stack}-{channel}-{latency}'
            result['against_control_default'] = compare(stack, twin, dest, dest/'compare-control-default.json')
            ok &= bool(result['against_control_default'].get('identical'))
    if mode == 'card-managed':
        twin = root/'outputs'/f'nemo-card-card-default-{stack}-{channel}-{latency}'
        if (twin/'score.json').is_file():  # where the card's command also fits the default allocator: the two must agree
            result['against_card_default'] = compare(stack, twin, dest, dest/'compare-card-default.json')
            ok &= bool(result['against_card_default'].get('identical'))
    return dict(result, passed=ok)


for stack in ('cu13', 'cu12'):  # the comparison tool must catch every planted difference before any comparison counts
    out = evidence/f'nemotron-compare-runs-selftest-{stack}.json'
    python = root/f'env/nemotron-official-{stack}/bin/python'
    done = subprocess.run([str(python), str(base/'tools/nemo_compare_runs.py'), 'selftest', str(stored_run(stack, 'sdm', '30.4')), '--json', str(out)],
                          env=dict(CLEAN, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    if done.returncode != 0:
        print('comparison tool self-test FAILED for', stack, done.stdout[-500:], done.stderr[-500:], flush=True)
        sys.exit(1)
    print('comparison tool self-test passed for', stack, flush=True)

for spec in sys.argv[1:]:
    try:
        result = run(spec)
    except Exception as error:  # record it and go on with the next condition
        result = dict(spec=spec, failed=True, passed=False, error=repr(error))
    stack, channel, latency, *rest = spec.split(':')
    mode = result.get('mode') or (rest[0] if rest else 'card')
    (evidence/f'nemotron-card-{mode}-{stack}-{channel}-{latency}.json').write_text(json.dumps(result, indent=1)+'\n')
    m = result.get('monitor', {})
    print(spec, mode, 'PASSED' if result.get('passed') else 'NOT PASSED', result.get('skipped') or result.get('error') or '',
          'wall', m.get('wall_s'), 'slowdown', result.get('slowdown'), 'guard', m.get('stopped_by_guard'), 'RAM min', m.get('host_min_available_gib'),
          'swap', m.get('swap_growth_max_gib'), 'GPU max', m.get('gpu_used_max_mib'), 'PCIe', (m.get('pcie_rx_gib'), m.get('pcie_tx_gib')),
          'allocator active', result.get('allocator_active'), 'DER', (result.get('score') or {}).get('DER_percent'),
          'stored', (result.get('stored_score') or {}).get('DER_percent'), 'identical to stored', (result.get('against_stored') or {}).get('identical'),
          flush=True)
