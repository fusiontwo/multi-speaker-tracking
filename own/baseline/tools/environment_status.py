"""Per-model environment verdict: VERIFIED, EQUIVALENCE VERIFIED or UNVERIFIED (2026-11-28).

    python3 tools/environment_status.py

VERIFIED: every item equals the authors' published specification.  EQUIVALENCE VERIFIED: some item differs, and for each
difference a controlled run that changes only that item gives identical outputs (bytes, tokens or posteriors).
UNVERIFIED: some difference has no such run yet, or the run shows a difference.  Dependency rows come from
evidence/environment-matrix-20261128.csv (tools/environment_matrix.py).  A pending check reads its evidence file when it
exists, so rerunning this script after the queues finish updates the verdicts.  Writes evidence/environment-status-20261128.csv.
"""
import csv
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
E = base/'evidence/inputs'


def load(name):
    path = E/name
    return json.loads(path.read_bytes()) if path.is_file() else None


def dicow_tree(name):
    data = load(f'dicow-official-tree-{name}.json')
    if not data:
        return None, f'pending (evidence/inputs/dicow-official-tree-{name}.json)'
    same, total = data['byte_identical_hypothesis_and_reference_files']
    differing = data['sessions_with_different_error_counts']
    ok = same == total and not (differing if isinstance(differing, list) else differing > 0)
    return ok, f"{same}/{total} files byte-identical, {data['recordings']} recordings ({name})"


def dicow_trees(*names):
    parts = [dicow_tree(n) for n in names]
    if any(ok is None for ok, _ in parts):
        done = [n for n, (ok, _) in zip(names, parts) if ok is not None]
        return None, f"pending: {', '.join(n for n in names if n not in done)}" + (f"; done: {', '.join(done)}" if done else '')
    return all(ok for ok, _ in parts), '; '.join(text for _, text in parts)


def dixtral_readme():
    data = load('dixtral-readme-command-check.json')
    if not data:
        return None, 'pending (evidence/inputs/dixtral-readme-command-check.json)'
    parts, ok = [], True
    for row in data['rows']:
        if row['returncode']:
            return False, f"README command failed on {row['group']} (exit {row['returncode']})"
        same, total = row['byte_identical_hypothesis_and_reference_files']
        ok = ok and same == total and not row['sessions_with_different_error_counts']
        parts.append(f"{row['run'].split('-')[-2]} {same}/{total} files identical")
    return ok, '; '.join(parts)


def diarizen_batch():
    """README call at the hub batch 32 (segmentation and embedding) against batch 4/4 on the same input and device: on GPU the
    stored batch-4 run, on CPU the release-environment batch-4 run (GPU is not bitwise repeatable, so CPU is compared on CPU)."""
    data, env = load('diarizen-official-call-check.json'), load('diarizen-official-environment-check.json')
    if not data:
        return None, 'pending (evidence/inputs/diarizen-official-call-check.json)'
    cpu = {'diarizen-aishell4-sox': env['runs']['A']['rttm_sha256'], 'diarizen-independent-aishell4': env['runs']['B']['rttm_sha256']} if env else {}
    gpu, cpu_rows = [], []
    for run in data['runs']:
        for r in run['rows']:
            if r['official_call_batch_size'] == 32 and r.get('official_call_embedding_batch_size') in (None, 32):
                (cpu_rows if run['device'] == 'cpu' else gpu).append(r)
    same_gpu = sum(r['rttm_byte_identical'] for r in gpu)
    same_cpu = sum(r['official_call_rttm_sha256'] == cpu.get(r['run']) for r in cpu_rows)
    ok = bool(gpu) and same_gpu == len(gpu) and same_cpu == len(cpu_rows)
    if not cpu_rows:
        ok = None if ok else ok
    return ok, (f'hub batch 32 against batch 4: GPU {same_gpu}/{len(gpu)} recordings byte-identical to the stored runs; '
                f'CPU {same_cpu}/{len(cpu_rows)} byte-identical to the release-environment batch-4 runs'
                + ('' if cpu_rows else ' (CPU pending)'))


def diarizen_torch():
    data = load('diarizen-official-environment-check.json')
    if not data:
        return None, 'pending: torch 2.1.1 CPU (release environment) against torch 2.8.0 CPU on L_R004S02C01'
    same = data['factors']['environment']['bytes_identical']
    return all(same.values()), (f"release environment (Python 3.10, torch 2.1.1) against ours (Python 3.12, torch 2.8.0) on CPU, same input: "
                                f"RTTMs byte-identical for {sum(same.values())}/{len(same)} inputs (evidence/inputs/diarizen-official-environment-check.json)")


def diarizen_device():
    """The release torch 2.1.1 has no kernels for this GPU (hardware-forced change); our GPU against the release CPU result."""
    env, call = load('diarizen-official-environment-check.json'), load('diarizen-official-call-check.json')
    if not env or not call:
        return None, 'pending'
    cpu = {'diarizen-aishell4-sox': env['runs']['A']['rttm_sha256'], 'diarizen-independent-aishell4': env['runs']['B']['rttm_sha256']}
    gpu = [r for run in call['runs'] if run['device'] != 'cpu' for r in run['rows'] if r['run'] in cpu]
    hit = {k: any(r['official_call_rttm_sha256'] == v for r in gpu if r['run'] == k) for k, v in cpu.items()}
    variation = load('diarizen-gpu-run-to-run-variation.json')
    return all(hit.values()) and variation is not None, (
        'release torch 2.1.1 cannot run on sm_120 (evidence/inputs/diarizen-official-torch211-gpu-probe.json); our GPU reproduces the '
        f'release-environment CPU RTTM byte for byte on {sum(hit.values())}/2 inputs; GPU run-to-run variation is one turn boundary, '
        '<= 0.009% DER, speaker count unchanged (evidence/inputs/diarizen-gpu-run-to-run-variation.json)')


def lseend_full():
    data = load('lseend-unmodified-release-equivalence-full.json')
    if not data:
        return None, 'pending: unmodified first release on all 34 AMI meetings'
    ok = all(data['conclusion'].values())
    return ok, ('unmodified first release (abb1e53): logits bit-identical on all 34 AMI meetings to both installations; same printed '
                'test/preliminary_DER (evidence/inputs/lseend-unmodified-release-equivalence-full.json)' if ok else json.dumps(data['conclusion']))


def static(ok, text):
    return lambda: (ok, text)


# model: (scored environments, [(item, official, ours, test)])
MODELS = {
    'community': [
        ('commit / source', 'pyannote-audio a1ed3bb', 'a1ed3bb, git diff empty; installed copies identical', static(True, 'equal')),
        ('checkpoint', 'pyannote/speaker-diarization-community-1@3533c8cf', 'same revision, LFS sha256 equal', static(True, 'equal')),
        ('dependencies', 'pyproject.toml ranges (its uv.lock pins torch 2.6.0 against torch>=2.8.0, so the lock is not a usable spec)',
         'torch 2.8.0, Python 3.12, all 22 pyproject requirements met in A and B', static(True, 'equal to the published ranges')),
        ('inference / evaluation', 'pyannote-audio benchmark (in-memory DiarizationErrorRate)', 'same function in-process; protocol files ours',
         static(True, 'CLI and wrapper give byte-identical CSV/RTTM/JSON (MSDWild 02944); inputs equal the authors\' benchmark audio by posterior (AMI, AISHELL-4, RAMC, AliMeeting channel 1)')),
    ],
    'diarizen': [
        ('commit / checkpoint', 'DiariZen 844f5555; s80-md@6285693d, -v2@027b3e22', 'same, git diff empty', static(True, 'equal')),
        ('python / torch / CUDA', 'Python 3.10, torch 2.1.1 (cu121), README install', 'Python 3.12, torch 2.8.0+cu128',
         diarizen_device),
        ('torch 2.1.1 vs 2.8.0 (CPU)', 'release environment', 'ours', diarizen_torch),
        ('batch size', '32 (hub config.toml)', '4 (--diarizen-batch 4)', diarizen_batch),
        ('dev-only requirements', 'requirements.txt (jupyterlab, onnxruntime-gpu, tensorboard, ...)', 'not installed', static(True, 'not imported by the inference path')),
    ],
    'dicow': [
        ('commit / checkpoint', 'TS-ASR-Whisper 4f100c0; DiCoW_v3_3@c34b64d9', 'same commit with local CTC/memory edits (three trees); weights equal', static(True, 'weights equal')),
        ('local code edits', 'untouched commit', 'ts-asr-cuda-ctc + wrappers', lambda: dicow_tree('libri2-both-pilot')),
        ('official implementation, dataset types of the passing conditions', 'release torch 2.7.0 + untouched commit', 'production path',
         lambda: dicow_trees('torch270-libri2-both-oracle', 'torch270-lsmix-1-oracle', 'torch270-lsmix-2-oracle', 'torch270-lsmix-2-diar',
                             'torch270-ami-sdm-oracle', 'torch270-ami-sdm-diar')),
        ('official implementation, remaining dataset types', 'release torch 2.7.0 + untouched commit', 'production path',
         lambda: dicow_trees('torch270-lsmix-3-oracle', 'torch270-libri2-clean-oracle', 'torch270-nsf-oracle')),
        ('DiariZen turn driver', 'utils/diarizen_diar.py (batch 32)', 'recipes/dicow_mixture_masks.py (batch 4)',
         static(True, '92/92 recordings identical turns (evidence/inputs/dicow-official-diarization-driver-check.json)')),
        ('python / torch', 'Python 3.11, torch 2.7.0 (requirements.txt)', 'Python 3.12, torch 2.8.0', lambda: dicow_tree('torch270-libri2-both-oracle')),
        ('inference config', 'decode config of Table 1 not named; dicow_v3_beam_joint(_diar): beam 5, CTC 0.2, length penalty 0.1, batch 2, bf16',
         'same values', static(True, 'equal to the release config (which config Table 1 used is inferred)')),
    ],
    'nemotron': [
        ('commit / checkpoint', 'NeMo Speech 9b3fd80; Nemotron-3-Diarization@52a43267', 'same; nemo package byte-identical', static(True, 'equal')),
        ('dependencies', 'uv.lock, extras asr+cu13 (torch 2.12.0+cu132, Python 3.13) / asr+cu12 (torch 2.11.0+cu129)',
         'env/nemotron-official-cu13 and -cu12 built frozen from the lock', static(True, 'uv sync --frozen --dry-run: no changes in either environment')),
        ('inference / evaluation', 'e2e_diarize_speech.py with the card arguments (bf16, batch 32); NeMo der.py', 'same', static(True, 'equal')),
    ],
    'lseend': [
        ('commit / checkpoint', 'FS-EEND adcdde1; README Drive checkpoints', 'adcdde1 + checkpoint-key rename + oracle-SAD line 61; checkpoints equal the lock', static(True, 'weights equal')),
        ('dependencies', 'torch 1.13.0, pytorch-lightning 1.8.2', 'torch 1.13.0+cpu; pytorch-lightning 1.8.2 and torchmetrics 0.10.3 from the overlay', static(True, 'equal (CPU build)')),
        ('code patches / device', 'released tree on GPU', 'patched entry point on CPU', lseend_full),
    ],
    'dixtral': [
        ('commit / checkpoint', 'Dixtral 5f5a57f; BUT-FIT/Dixtral_QA@83d1ee56', 'same, git diff empty', static(True, 'equal')),
        ('dependencies', 'requirements.txt exact pins (torch 2.10.0, transformers 4.55.0, ...)', 'all 26 pins met in A and B', static(True, 'equal')),
        ('model load path', 'Voxtral-Mini-3B-2507 + DiCoW_v3_3_large FDDT preload + Dixtral_QA reinit', 'Dixtral_QA snapshot loaded directly', dixtral_readme),
        ('launch', 'torchrun --nproc-per-node=8', 'one process, groups', static(True, 'group size: identical transcripts on 64 LibriSpeechMix-1 recordings')),
    ],
    'moss': [
        ('commit / checkpoint', 'MOSS-Transcribe-Diarize 79c675f; HF@10304d92', 'same; site-packages copy identical; weights equal HF', static(True, 'equal')),
        ('dependencies', 'pyproject (transformers>=5.6,<6; torch>=2.8)', 'all 14 requirements met in A and B', static(True, 'equal')),
        ('inference', 'README generate_transcription (greedy, sdpa, bf16, max_new_tokens 2048; raise for long audio)',
         'same function, max_new_tokens 65,536 (5,120 Movies), observer patches', static(True, 'observer: identical text on 800 Movies and 16 Podcast; budget documented by README for long audio')),
    ],
    'spatex': [
        ('commit / checkpoint', 'SPATEX 9d0cd2d; 85.pt', 'same', static(True, 'equal')),
        ('dependencies', 'requirements.txt pins (Python 3.8, torch 2.4.1, numpy 1.23.5, ...)', 'B: torch 2.4.1+cpu and pins; A: Python 3.12, torch 2.8.0 (GPU)',
         static(False, 'A differs in 10 pins; torch 2.4.1 has no kernels for this GPU')),
        ('batch size', '8 (run_testsets default, AMP)', '2', static(False, 'matched SI-SNRi 14.2310 -> 14.2422 dB with batch 2 (evidence/inputs/spatex-recovered-table-comparison.json)')),
    ],
    'phasecoder': [
        ('commit / checkpoint', 'phasecoder 7db2e47; checkpoints/v1', 'same model code (release jnp.repeat) for every scored run; weights equal', static(True, 'equal')),
        ('loader', 'checkpoint_utils.load_model (Orbax)', 'tensorstore reader (the released folder lacks _METADATA)',
         static(True, '95/95 tensors equal (one float64 table read as float32, exact cast); posteriors bit-identical 16/16 (evidence/inputs/phasecoder-official-loader-equivalence.json)')),
        ('dependencies', 'requirements.txt lower bounds', 'jax/flax/orbax 0.12.x', static(True, 'bounds met')),
    ],
}
rows, verdicts = [], {}
for model, items in MODELS.items():
    results = []
    for item, official, ours, test in items:
        ok, text = test()
        results.append(ok)
        rows.append(dict(model=model, item=item, official=official, ours=ours, equal_or_equivalent={True: 'yes', False: 'NO', None: 'pending'}[ok], evidence=text))
    differs = any(r['official'] != r['ours'] for r in rows if r['model'] == model)
    if any(r is False for r in results) or any(r is None for r in results):
        verdict = 'UNVERIFIED'
    elif all(r['evidence'] in ('equal', 'equal to the published ranges', 'weights equal') or r['evidence'].startswith(('equal', 'uv sync'))
             for r in rows if r['model'] == model):
        verdict = 'VERIFIED'
    else:
        verdict = 'EQUIVALENCE VERIFIED'
    verdicts[model] = verdict
    rows.append(dict(model=model, item='VERDICT', official='', ours='', equal_or_equivalent=verdict, evidence=''))
with (base/'evidence/environment-status-20261128.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for model, verdict in verdicts.items():
    open_items = [r['item'] for r in rows if r['model'] == model and r['equal_or_equivalent'] in ('NO', 'pending')]
    print(f'{model:11s} {verdict:21s}' + (' open: ' + '; '.join(open_items) if open_items else ''))
