"""One command per model: run the fixed official evaluation (both installations) and score it.

    python3 tools/reproduce.py MODEL [--installation A|B|both] [--dry-run]
    python3 tools/reproduce.py --show MODEL      # the fixed environment, source, checkpoint and commands
    python3 tools/reproduce.py --baselines [--dry-run]   # every BASELINE READY model, restricted to its card's setting
    python3 tools/reproduce.py --baselines --fresh-sample  # new inference on a representative sample of every READY path
    python3 tools/reproduce.py --freeze                    # research_baseline/BASELINES_FROZEN.json

Two verifications, kept apart:
  reuse (--baselines): every runner verifies the stored inputs and outputs of its scored folders (hashes), finishes interrupted
      work and re-scores; on a fresh checkout the same command creates the folders from nothing (full inference).
  fresh sample (--baselines --fresh-sample): tools/fresh_sample_check.py starts each READY runner from nothing on a
      representative sample in a new folder outputs/fresh-sample-<time>/ and compares its outputs with the stored ones.

Models in the zero-cost scope (PROTOCOL.md "Zero-cost official scope"): community diarizen dicow nemotron lseend dixtral
spatex phasecoder.  Every command is the verified runner that produced the scored folders; all of them skip finished work
and resume interrupted work, so on this machine they verify or continue, and on a fresh checkout (after tools/bootstrap.py,
tools/fetch_hub.py and the data preparation in reproduction_commands.md) they recreate the folders.  Scoring and the
status of record always come from tools/results.py.  Environments are pinned in locks/environments/<env>.txt,
sources in locks/sources.json, checkpoints in locks/hub.json and locks/direct.json.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
r = (base/'.artifacts').resolve()
E = lambda env: f'{r}/env/{env}/bin/python'
NEMO = ('sdm:30.4 sdm:1.04 sdm:0.64 sdm:0.32 ihm:30.4 ihm:1.04 ihm:0.64 ihm:0.32 ali-far:30.4 ali-far:1.04 ali-far:0.64 ali-far:0.32 '
        'ali-near:30.4 ali-near:1.04 ali-near:0.64 ali-near:0.32 nsf-sc:30.4 nsf-sc:1.04 nsf-sc:0.64 nsf-sc:0.32 '
        'nsf-mhm:30.4 nsf-mhm:1.04 nsf-mhm:0.64 nsf-mhm:0.32')
DICOW = ('ami-sdm:oracle ami-sdm:diar ami-ihm:oracle ami-ihm:diar nsf:oracle nsf:diar lsmix-1:oracle lsmix-1:diar lsmix-2:oracle '
         'lsmix-2:diar lsmix-3:oracle lsmix-3:diar libri2-clean:oracle libri2-clean:diar libri2-both:oracle libri2-both:diar '
         'libri3-clean:oracle libri3-clean:diar libri3-both:oracle libri3-both:diar')
DIARIZEN = [('sdm', 'diarizen-gpu-batch4-sdm', 'diarizen-independent-sdm-3'), ('alimeeting', None, None), ('aishell4', 'diarizen-aishell4-sox', None),
            ('nsf', None, None), ('msdwild', None, None), ('ramc', None, None), ('voxconverse', None, None)]
COMMUNITY_ENV = 'HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1'


def gpu(command, folder, done):
    """Run COMMAND under the large-GPU lease, unless FOLDER is finished (test `done`): then the runner only verifies its stored
    files and exits without touching the GPU, so a reuse verification never waits for another job's lease."""
    return f'if {done.format(d=folder)}; then {command}; else flock {r}/large-gpu.lock {command}; fi'


DIARIZEN_DONE = "grep -q 'OVERALL' {d}/dscore.txt 2>/dev/null"
# The measurement of record of the approved DiariZen scope is the release batch 32 (recipes/remediation_diarizen_batch32.sh:
# config.toml, no --diarizen-batch, both GPU leases, expandable_segments allocator), folders <model>[-independent]-b32-<corpus>.
DIARIZEN_B32 = ('sdm', 'alimeeting', 'nsf', 'msdwild', 'voxconverse')


def gpu2(command, folder, done):
    """gpu() for a runner that holds both GPU leases (DiariZen batch 32 needs the GPU alone)."""
    return f'if {done.format(d=folder)}; then {command}; else flock {r}/large-gpu.lock flock {r}/dicow-second-gpu.lock {command}; fi'
COMMUNITY_DONE = 'test -f {d}/score.json'
# DiCoW (user directive 2026-11-28 §9 DiCoW; PROTOCOL.md 2026-11-29): the UNTOUCHED official tree in the pinned torch 2.7.0
# installations a (env/dicow-official-torch270, src/ts-asr-pristine-4f100c039dd1) and b (env/dicow-official-torch270-b, its own
# copy) is the baseline path. Per approved condition and installation, as recipes/dicow_official_queue_20261129*.sh ran them:
# the official DiariZen segment driver (DiariZen-segment conditions; utils/diarizen_diar.py in the installation's DiariZen
# environment), the whole-condition decode in ONE src/main.py process, and the release's 8-process launcher check (PROTOCOL.md
# 00:08 / 17:18). A step whose passed record was written by the current version of its tool, on an unchanged cut set (for a
# DiariZen-segment decode or launcher check: the cut set of the installation's current driver record), is not repeated; every
# other step runs and takes both GPU leases itself. The modified-tree worker comes first: its scored first-installation folders
# (history, never a measurement) give each condition's roster, which tools/dicow_official_full.py checks the official manifest
# against; with every item finished it only verifies them.
DICOW_APPROVED = [('ami-sdm', 'oracle'), ('ami-sdm', 'diar'), ('ami-ihm', 'oracle'), ('ami-ihm', 'diar'),
                  ('lsmix-1', 'oracle'), ('lsmix-1', 'diar'), ('lsmix-2', 'oracle'), ('lsmix-2', 'diar')]
def dicow_done(record, tool, driver=None):
    return f'python3 tools/dicow_step_done.py {record} {tool}' + (f' {driver}' if driver else '')


def dicow_official(i):
    s, out = ('-b' if i == 'b' else ''), []
    for split, kind in DICOW_APPROVED:
        run = f"dicow-{split}-{'oracle-ctc-native' if kind == 'oracle' else 'diar-direct-ctc-native'}"
        record = lambda label: f'evidence/inputs/{label}{s}-{run}.json'
        driver = record('dicow-official-diarizen-driver') if kind == 'diar' else None
        if driver:
            out.append(f"{dicow_done(driver, 'tools/dicow_official_diar.py')} || python3 -u tools/dicow_official_diar.py {run} --installation {i}")
        out.append(f"{dicow_done(record('dicow-official-full'), 'tools/dicow_official_full.py', driver)} || "
                   f"python3 -u tools/dicow_official_full.py {run} --installation {i}")
        out.append(f"{dicow_done(record('dicow-launcher-batch'), 'tools/dicow_launcher_batch.py', driver)} || "
                   f"python3 -u tools/dicow_launcher_batch.py {run} --installation {i}")
    return out


def diarizen(installation, approved_only=False):
    out = []
    for corpus, first, second in DIARIZEN:
        if corpus in DIARIZEN_B32:
            for model in ('diarizen', 'diarizen-v2'):
                env, name = (('diarizen-gpu', f'{model}-b32-{corpus}') if installation == 'A' else
                             ('diarizen-independent', f'{model}-independent-b32-{corpus}'))
                out.append(gpu2(f'env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {E(env)} recipes/ami.py {model} {corpus} '
                                f'{r}/outputs/{name} --resume', f'{r}/outputs/{name}', DIARIZEN_DONE))
            continue
        if approved_only:  # AISHELL-4 and RAMC are withdrawn from the approved scope; their batch-4 runs stay the record
            continue
        for model in ('diarizen', 'diarizen-v2'):
            if installation == 'A':
                name = first if model == 'diarizen' and first else f'{model}-{corpus}'
                env, extra = 'diarizen-gpu', ''
            else:
                name = second if model == 'diarizen' and second else f'{model}-independent-{corpus}'
                env, extra = 'diarizen-independent', ''
            if corpus == 'aishell4' and model == 'diarizen-v2':  # PROTOCOL.md "DiariZen AISHELL-4 repeatable SoX dither"
                # the registered sox -R conversion of s80 (first installation; outside the tolerance, so no repeat) comes first:
                # both v2 -R runs hard-link its mono files when the PCM is identical, exactly as their stored commands do
                if installation == 'A':
                    out.append(gpu(f'{E(env)} recipes/ami.py diarizen aishell4 {r}/outputs/diarizen-aishell4-soxr --diarizen-batch 4 --sox-repeatable --resume', f'{r}/outputs/diarizen-aishell4-soxr', DIARIZEN_DONE))
                name, extra = name.replace('aishell4', 'aishell4-soxr'), f' --sox-repeatable --share-identical-mono {r}/outputs/diarizen-aishell4-soxr'
            out.append(gpu(f'{E(env)} recipes/ami.py {model} {corpus} {r}/outputs/{name} --diarizen-batch 4{extra} --resume', f'{r}/outputs/{name}', DIARIZEN_DONE))
    return out


MODELS = {
    'community': dict(
        source='community', checkpoint='community', envs=('community', 'community-independent'),
        A=[f'env {COMMUNITY_ENV} python3 tools/run_community_benchmark.py sdm ihm aishell4 voxconverse msdwild ramc',
           gpu(f'env {COMMUNITY_ENV} {E("community")} recipes/community_benchmark.py alimeeting {r}/outputs/community-benchmark-alimeeting-channel1 --alimeeting-channel 1 --device cuda', f'{r}/outputs/community-benchmark-alimeeting-channel1', COMMUNITY_DONE),
           gpu(f'env {COMMUNITY_ENV} {E("community")} recipes/community_benchmark.py ava {r}/outputs/community-benchmark-ava-excerpts --ava-excerpts --device cuda', f'{r}/outputs/community-benchmark-ava-excerpts', COMMUNITY_DONE)],
        B=[f'env {COMMUNITY_ENV} python3 tools/run_community_benchmark.py sdm ihm aishell4 voxconverse msdwild ramc --independent',
           gpu(f'env {COMMUNITY_ENV} {E("community-independent")} recipes/community_benchmark.py alimeeting {r}/outputs/community-benchmark-independent-alimeeting-channel1 --alimeeting-channel 1 --device cuda', f'{r}/outputs/community-benchmark-independent-alimeeting-channel1', COMMUNITY_DONE),
           gpu(f'env {COMMUNITY_ENV} {E("community-independent")} recipes/community_benchmark.py ava {r}/outputs/community-benchmark-independent-ava-excerpts --ava-excerpts --device cuda', f'{r}/outputs/community-benchmark-independent-ava-excerpts', COMMUNITY_DONE)],
        score=['python3 tools/ramc_two_participant_rescore.py']),
    'diarizen': dict(source='diarizen', checkpoint='diarizen', envs=('diarizen-gpu', 'diarizen-independent'),
                     A=diarizen('A'), B=diarizen('B'), score=[]),
    'dicow': dict(
        source='ts-asr', checkpoint='dicow', envs=('dicow-official-torch270', 'dicow-official-torch270-b'),
        A=[f'env DICOW_CUDA_MEMORY_FRACTION=0.4 DICOW_GROUP_SIZE=256 DICOW_SESSION_GROUP_SIZE=16 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 '
           f"DICOW_GPU_LOCK={r}/large-gpu.lock python3 -u tools/night_dicow_worker.py {' '.join(f'{s}:{k}' for s, k in DICOW_APPROVED)}"]
          + dicow_official('a'),
        B=dicow_official('b'), score=[],
        note=('the official tree in installations a and b is the measurement (tools/dicow_official_full.py); the modified-tree worker '
              'only supplies the scored rosters (history). The other registered conditions (outside the approved scope) have only '
              f'modified-tree history: python3 -u tools/night_dicow_worker.py {DICOW}')),
    'nemotron': dict(
        source='nemotron', checkpoint='nemotron', envs=('nemotron-official-cu13', 'nemotron-official-cu12'),
        A=[f'env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python3 -u tools/night_nemo_official.py first {NEMO}'],
        B=[f'env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python3 -u tools/night_nemo_official.py repeat {NEMO}'], score=[]),
    'lseend': dict(
        source='lseend', checkpoint=None, envs=('lseend', 'lseend-independent'),
        # the runner refuses an existing output folder; a finished split (score.json) is skipped like the other runners' finished work
        A=[f'test -f {r}/outputs/lseend-native-{s}/score.json || env PYTHONPATH={r}/env/lseend-lightning-overlay {E("lseend")} recipes/lseend_official_test_step.py --split {s} --full --output {r}/outputs/lseend-native-{s}' for s in ('test', 'dev')],
        B=[f'test -f {r}/outputs/lseend-native-independent-{s}/score.json || env PYTHONPATH={r}/env/lseend-independent-lightning-overlay {E("lseend-independent")} recipes/lseend_official_test_step.py --split {s} --full --output {r}/outputs/lseend-native-independent-{s}' for s in ('test', 'dev')],
        score=[f'{E("lseend")} -I -B tools/lseend_frame_rescore.py {s} --out evidence/inputs/lseend-frame-rescore-{s}-primary.json' for s in ('test', 'dev')]
              + [f"env LSEEND_OVERLAY=lseend-independent-lightning-overlay {E('lseend-independent')} -I -B tools/lseend_frame_rescore.py {s} --run 'lseend-native-independent-{{split}}' --out evidence/inputs/lseend-frame-rescore-{s}-independent.json" for s in ('test', 'dev')]),
    'dixtral': dict(  # the pinned runtime lives in /dev/shm (RAM); `build` re-creates it from locks/dixtral-torch210-cuda.json after a reboot
        source='dixtral', checkpoint='dixtral', envs=('/dev/shm/dixtral-torch210-1000/venv', '/dev/shm/dixtral-torch210-1000-independent/venv'),
        A=[f'{E("dixtral-gpu")} tools/dixtral_torch210_runtime.py build', 'python3 -u tools/run_dixtral_asr.py --pinned-runtime lsmix-1 lsmix-2 lsmix-3 ami-sdm nsf'],
        B=[f'{E("dixtral-independent")} tools/dixtral_torch210_runtime.py build --independent', 'python3 -u tools/night_dixtral_b.py lsmix-1 lsmix-2 lsmix-3 ami-sdm nsf'], score=[]),
    'spatex': dict(
        source='spatex', checkpoint=None, envs=('spatex-gpu', 'spatex'),
        A=[f'{E("spatex")} recipes/spatex_recovered_table.py {s} --count 500 --device cpu --default-batch' for s in ('1_4ch_fixed', '3_var_match', '4_var_unmatch')],
        B=[], score=[], note='independent reproduction only: the authors\' saved scenes are unpublished'),
    'phasecoder': dict(
        source='phasecoder', checkpoint=None, envs=('phasecoder', 'phasecoder-independent'),
        A=[f'env PYTHONPATH={r}/src/phasecoder {E("phasecoder")} recipes/phasecoder_release_layout.py {c} {r}/outputs/{n} --fractional-pcm{x}'
           for c, n, x in (('rsl_dev', 'phase-rsl-dev-fractional', ''), ('rsl', 'phase-rsl-fractional', ''), ('locata', 'phase-locata-tracked', ' --tracked-microphones'))],
        B=[f'env PYTHONPATH={r}/src/phasecoder {E("phasecoder-independent")} recipes/phasecoder_release_layout.py {c} {r}/outputs/{n}-independent --fractional-pcm{x}'
           for c, n, x in (('rsl_dev', 'phase-rsl-dev-fractional', ''), ('rsl', 'phase-rsl-fractional', ''), ('locata', 'phase-locata-tracked', ' --tracked-microphones'))],
        score=[], note='the evaluated recording lists and speech-frame rule are undocumented; scores stay unverified'),
}
# The code and registers that decide a verdict are part of every frozen model (audit/machinery/FINDINGS.md M7).
VERDICT_CODE = {'tools/results.py', 'tools/status_levels.py', 'tools/master_evaluation.py', 'tools/publish_protocol_audit.py',
                'tools/diarization_score_files.py', 'tools/acceptance_test.py', 'tools/dicow_official_checks.py', 'tools/dixtral_asr_runs.py',
                'recipes/dicow_batch_checkpoints.py', 'recipes/dicow_cached_eval.py', 'research_baseline/approved_scope.json',
                'research_baseline/post_hoc_decisions.json'}
# BASELINE READY models (research_baseline/BASELINE_CARDS.md) and the part of their commands that is the card's setting.
SETTINGS = {  # each model's card setting; which of them is READY is computed below, never written here
    'community': {},
    'lseend': {},
    'dixtral': dict(A=[MODELS['dixtral']['A'][0], 'python3 -u tools/run_dixtral_asr.py --pinned-runtime lsmix-1 lsmix-2 lsmix-3'],
                    B=[MODELS['dixtral']['B'][0], 'python3 -u tools/night_dixtral_b.py lsmix-1 lsmix-2 lsmix-3']),
    'dicow': {},  # MODELS['dicow'] is already the approved scope (DICOW_APPROVED)
    'diarizen': dict(A=diarizen('A', approved_only=True), B=diarizen('B', approved_only=True)),  # s80-md and s80-md-v2, approved scope, batch 32
}
# Readiness is computed (independent audit M8, re-audit 2026-11-29): tools/status_levels.py from the master table, the approved
# scope and audit/REAUDIT.json. Only computed-READY models are reused, fresh-sampled and frozen.
subprocess.run([sys.executable, str(base/'tools/status_levels.py')], check=True, stdout=subprocess.DEVNULL)
import csv as _csv
with (base/'evidence/status-levels-by-model.csv').open() as _stream:
    _computed = {r['model'] for r in _csv.DictReader(_stream) if r['baseline_ready'] == 'True'}
READY = {m: s for m, s in SETTINGS.items() if m in _computed}
def REUSE_TOOLS():
    """SHA-256 of the tools a reuse verification runs; recorded on the first line of its log."""
    import hashlib
    return {f: hashlib.sha256((base/f).read_bytes()).hexdigest() for f in sorted({'tools/reproduce.py', *VERDICT_CODE}) if (base/f).is_file()}


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('model', choices=MODELS, nargs='?')
parser.add_argument('--baselines', action='store_true')
parser.add_argument('--setting', action='store_true', help='only the commands of the BASELINE READY setting')
parser.add_argument('--freeze', action='store_true', help='write research_baseline/BASELINES_FROZEN.json for every READY baseline')
parser.add_argument('--fresh-sample', action='store_true', help='with --baselines: fresh inference on a representative sample per READY path')
parser.add_argument('--installation', choices=('A', 'B', 'both'), default='both')
parser.add_argument('--dry-run', action='store_true')
parser.add_argument('--show', action='store_true')
args = parser.parse_args()
# Frozen scope of each READY baseline: model rows of master_evaluation.csv (dataset prefixes) and reference environments.
SCOPE = {
    'community': dict(datasets=None, checkpoints=['hub:community'], reference_envs=[]),
    'lseend': dict(datasets=['AMI eval', 'AMI dev', 'AMI test'], checkpoints=['direct:lseend/ami.ckpt'], reference_envs=[]),
    'dixtral': dict(datasets=['LibriSpeechMix'], checkpoints=['hub:dixtral'], reference_envs=[]),
    'dicow': dict(datasets=['AMI SDM', 'AMI IHM-mix', 'LibriSpeechMix 1', 'LibriSpeechMix 2'],
                  checkpoints=['hub:dicow', 'hub:diarizen', 'hub:embedding'],  # the segment driver runs DiariZen s80-md (and its embedding)
                  reference_envs=['diarizen-gpu', 'diarizen-independent', 'dicow-paper', 'dicow-independent']),  # driver; roster (history)
    'diarizen': dict(datasets=None, checkpoints=['hub:diarizen', 'hub:diarizen-v2', 'hub:embedding'],
                     reference_envs=['diarizen-official-torch211']),
}
HELPERS = {'dicow': ['recipes/dicow_batches.py', 'recipes/dicow_paper.sh', 'tools/repeat_dicow.py', 'tools/dicow_runs.py', 'tools/run_dicow_primary.py',
                     'tools/dicow_official_tree_check.py', 'tools/native_speaker_batches.py', 'tools/dicow_condition_status.py',
                     'locks/dicow-diarizen-driver-overlay-sitecustomize.py'],
           'diarizen': ['recipes/scheduled_gpu.py', 'recipes/remediation_diarizen_batch32.sh'], 'dixtral': ['tools/dixtral_qa_native.py'], 'community': [], 'lseend': ['patches/lseend-real-checkpoint.patch']}
if args.freeze:
    import csv, hashlib, re, time
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    sources, hub, direct = (json.loads((base/f'locks/{n}.json').read_bytes()) for n in ('sources', 'hub', 'direct'))
    rows = list(csv.DictReader((base/'master_evaluation.csv').open()))
    out = dict(frozen_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'), git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base, text=True).strip(),
               runner=dict(path='tools/reproduce.py', sha256=sha(__file__), command='python3 tools/reproduce.py --baselines'), baselines={})
    sys.path.insert(0, str(base/'tools'))
    import status_levels  # readiness is computed, never written by hand (audit remediation 2026-11-28)
    by_condition = {}
    for row in rows:
        by_condition.setdefault(row['condition_id'], []).append(row)
    for model, setting in READY.items():
        spec = dict(MODELS[model], **setting)
        scope = SCOPE[model]
        ready, basis = status_levels.readiness(model, by_condition)
        commands = spec['A'] + spec.get('B', []) + spec['score']
        scripts = sorted({m for c in commands for m in re.findall(r'(?:tools|recipes)/[\w.-]+\.(?:py|sh)', c)} | set(HELPERS[model]) | VERDICT_CODE)
        envs = [Path(e).parent.name if e.startswith('/') else e for e in spec['envs']] + scope['reference_envs']
        checkpoints = {}
        for key in scope['checkpoints']:
            kind, name = key.split(':', 1)
            checkpoints[name] = hub[name] if kind == 'hub' else dict(sha256=direct[name] if isinstance(direct[name], str) else direct[name])
        conditions = [r for r in rows if r['model'] == model and (scope['datasets'] is None or r['dataset'].startswith(tuple(scope['datasets'])))
                      and (not scope.get('variant') or scope['variant'] in r['evaluation_condition'])]
        by_id = {}
        for r in conditions:
            c = by_id.setdefault(r['condition_id'], dict(dataset=r['dataset'], condition=r['evaluation_condition'], metrics={}))
            c['metrics'][r['metric']] = dict(published=r['published_score'], a=r['environment_a_score'], b=r['environment_b_score'], status=r['status'])
        for c in by_id.values():
            c['status'] = 'PASS' if {m['status'] for m in c['metrics'].values()} == {'PASS'} else sorted({m['status'] for m in c['metrics'].values()})[0]
        provisional = []
        if model == 'dicow':  # the official tree is the measurement: a PASS must be backed by its official records a and b
            # (tools/publish_protocol_audit.dicow_official_pair puts them into the row's evidence_path); the sample-level identity
            # checks of the modified trees (tools/dicow_official_checks.py) are history and no longer decide anything
            for cid, cond in by_id.items():
                listed = [p for r in conditions if r['condition_id'] == cid for p in json.loads(r['evidence_path'] or '[]')]
                # the run, from its official installation-a record (the evidence lists the official attempts first)
                run = next((Path(x).name[len('dicow-official-full-'):-len('.json')] for x in listed if Path(x).name.startswith('dicow-official-full-')
                            and not Path(x).name.startswith('dicow-official-full-b-')), None)
                # every official record and per-session table the PASS rests on, bound by SHA-256 (re-audit DC-M3)
                cond['official_run'] = run
                cond['official_records'] = {p: sha(base/p) for p in sorted({p for p in listed if Path(p).name.startswith((
                    'dicow-official-full-', 'dicow-official-tree-condition-', 'dicow-official-diarizen-driver', 'dicow-launcher-batch'))
                    or Path(p).name == 'all_session_wer.csv'}) if (base/p).is_file()}
                if cond['status'] == 'PASS' and not {f'evidence/inputs/dicow-official-full{s}-{run}.json' for s in ('', '-b')} <= set(cond['official_records']):
                    provisional.append(cid)
        out['baselines'][model] = dict(
            provisional_until_direct_check=sorted(provisional),
            source=dict(sources[spec['source']], key=spec['source']), checkpoints=checkpoints,
            environments={e: dict(lock=f'locks/environments/{e}.txt', sha256=sha(base/f'locks/environments/{e}.txt')) for e in envs},
            scripts={s: sha(base/s) for s in scripts if (base/s).is_file()}, commands=commands,
            conditions=by_id, strict_pass=sorted(k for k, c in by_id.items() if c['status'] == 'PASS'),
            not_passing=sorted(k for k, c in by_id.items() if c['status'] != 'PASS'),
            card='research_baseline/BASELINE_CARDS.md', note=spec.get('note'), ready=ready, readiness_basis=basis)
    # EVERY evidence file written by the current version of its tool is listed, not only the newest one: a failed check followed
    # by a passing retry with the same code must stay visible, and tools/acceptance_test.py fails on any listed failure
    # (verifier re-audit 2026-11-28 23:18). Files written by older tool versions are stale and are not listed.
    fresh_tool = sha(base/'tools/fresh_sample_check.py')
    # ... and that concerns a frozen (READY) model: a check of a model not yet READY belongs to that model's later approval
    current = lambda f: (json.loads(f.read_bytes()).get('tool_sha256') == fresh_tool
                         and bool(set(json.loads(f.read_bytes()).get('models', {})) & set(out['baselines'])))
    reuse_tools = json.dumps(REUSE_TOOLS(), sort_keys=True)
    bound = lambda f: f.read_text(errors='replace').split('\n', 1)[0] == f'# tools {reuse_tools}'
    out['verification'] = dict(
        fresh_sample={str(f.relative_to(base)): sha(f) for f in sorted((base/'evidence/inputs').glob('fresh-sample-check-*.json')) if current(f)},
        fresh_sample_tool=dict(path='tools/fresh_sample_check.py', sha256=fresh_tool),
        reuse={str(f.relative_to(base)): sha(f) for f in sorted((base/'evidence/inputs').glob('reproduce-baselines-reuse-*.log')) if bound(f)},
        restored_inputs={str(f.relative_to(base)): sha(f) for f in sorted((base/'evidence/inputs').glob('restore-repeatable-mono-*.json'))})
    target = base/'research_baseline/BASELINES_FROZEN.json'
    target.write_text(json.dumps(out, indent=1, sort_keys=True)+'\n')
    for model, b in out['baselines'].items():
        print(f"{model:10s} PASS {len(b['strict_pass'])}  not passing {len(b['not_passing'])}  envs {len(b['environments'])}  scripts {len(b['scripts'])}  checkpoints {list(b['checkpoints'])}")
    raise SystemExit(0)
if args.baselines and args.fresh_sample:
    command = [sys.executable, str(base/'tools/fresh_sample_check.py'), *READY]
    print('$', ' '.join(command), flush=True)
    raise SystemExit(0 if args.dry_run else subprocess.run(command, cwd=base).returncode)
if args.baselines:
    # The reuse verification writes its own evidence log: first line '# tools {...}' (SHA-256 of the tools it runs, so that a log
    # of older code is recognisably stale), then every command's output, a 'failed (N): ...' line at the first failure, and
    # 'EXIT <code>' as the last line (audit/machinery/FINDINGS.md M6, verifier re-audit 2026-11-28 23:18).
    assert args.model is None, '--baselines takes no model'
    import time
    log_path = base/'evidence/inputs'/f"reproduce-baselines-reuse-{time.strftime('%Y%m%d-%H%M')}.log"
    code = 0
    with (open(os.devnull, 'w') if args.dry_run else log_path.open('x')) as log:
        log.write(f'# tools {json.dumps(REUSE_TOOLS(), sort_keys=True)}\n')
        for model, setting in READY.items():
            flags = ['--installation', args.installation] + (['--dry-run'] if args.dry_run else []) + (['--setting'] if setting else [])
            print('#', model, flush=True)
            log.write(f'# {model}\n')
            log.flush()
            done = subprocess.run([sys.executable, __file__, model, *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            sys.stdout.write(done.stdout)
            log.write(done.stdout)
            if done.returncode:
                code = done.returncode
                log.write(f'failed ({code}): {model}\n')
                break
        log.write(f'EXIT {code}\n')
    print('wrote', log_path if not args.dry_run else '(dry run, no log)', 'EXIT', code)
    raise SystemExit(code)
assert args.model, 'MODEL or --baselines'
spec = dict(MODELS[args.model], **SETTINGS[args.model]) if args.setting else MODELS[args.model]
if args.show or args.dry_run:
    sources = json.loads((base/'locks/sources.json').read_bytes())
    hub = json.loads((base/'locks/hub.json').read_bytes())
    print('model', args.model)
    print('source', json.dumps(sources.get(spec['source'], {})))
    if spec['checkpoint']:
        print('checkpoint', hub[spec['checkpoint']]['id'], hub[spec['checkpoint']]['revision'])
    for env in spec['envs']:
        print('environment', env, '->', f"locks/environments/{Path(env).parent.name if env.startswith('/') else env}.txt")
    if spec.get('note'):
        print('note', spec['note'])
commands = (spec['A'] if args.installation in ('A', 'both') else []) + (spec['B'] if args.installation in ('B', 'both') else [])
commands += spec['score'] + [f'python3 tools/results.py --model {args.model}', 'python3 tools/status_levels.py']
for command in commands:
    print('$', command, flush=True)
    if not (args.dry_run or args.show):
        done = subprocess.run(command, shell=True, cwd=base, env=dict(os.environ, PATH=f"/home/yereum/miniconda3/bin:{os.environ.get('PATH', '')}"))
        if done.returncode:
            raise SystemExit(f'failed ({done.returncode}): {command}')
