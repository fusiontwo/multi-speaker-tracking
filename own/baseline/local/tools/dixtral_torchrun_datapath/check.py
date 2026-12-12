"""Dixtral: the real 8-process data path versus the launcher control's shards (audit/asr/FINDINGS.md M6), CPU only.

    python3 tools/dixtral_torchrun_datapath/check.py lsmix-1 [lsmix-2 lsmix-3]

README
------
Question. The release decodes with `torchrun --standalone --nnodes=1 --nproc-per-node=8 src/main.py` (scripts/submit_slurm.sh)
at per_device_eval_batch_size 2; every scored run here decoded in one process. tools/dixtral_launcher_control.py emulates the
8 ranks by decoding, for p = 0..7, the cuts of batches[p::8] (batches = consecutive pairs of CUTS) as a separate official
single-process decode. This tool checks, on CPU, whether the batches a real 8-process run gives the model are the batches
the control decodes, and what the official aggregation does with the even_batches padding.

Method, per split (the LibriSpeechMix manifests of evidence/inputs/dixtral-asr-protocol.json table_3):
1. Build the control's shards exactly as tools/dixtral_launcher_control.py does (same helpers from tools/dixtral_asr_runs.py,
   same reference.jsonl.gz serialization; the decompressed bytes are compared with the shard the control itself wrote, where
   one exists).
2. Decode control shard 0 in one plain process through instrumented_main.py and measure its memory (PSS and RSS of the
   process tree, which includes its DataLoader worker). Launch the 8-process run only if 8x that (+20%, +0.5 GB) stays under
   12 GB and leaves MemAvailable above 15 GiB.
3. Run the real launcher: torchrun --standalone --nnodes=1 --nproc-per-node=8 instrumented_main.py <the Hydra overrides of
   recipes/dixtral_asr.sh plus +training.use_cpu=true>, CUDA_VISIBLE_DEVICES= (Accelerate MULTI_CPU, gloo), on the full
   official manifest, from the unmodified official tree (PYTHONDONTWRITEBYTECODE=1; `git status` checked before and after).
4. Decode the other 7 control shards the same way (one process each).
5. Compare (a) every rank's observed batches with control shard p's observed batches, and the batch compositions as sets,
   including the even_batches padding batches; (b) the SHA-256 of every collated tensor and of every tensor handed to
   generate(), per batch composition, real run versus control; (c) the rows the main process aggregates (order, duplicates,
   which rank/step they came from) and every final per-session file (ref.json, tcp_wer_hyp.json, tc_orc_wer_hyp.json)
   between the real run and the control shards.
instrumented_main.py replaces only the model (DixtralForConditionalGeneration.from_pretrained returns a stub; no weights are
read) and adds pass-through observers; see its docstring. The stub's dummy hypothesis for a row is a word derived from the
SHA-256 of the batch's model inputs and the row's slot, so equal final files mean equal batch composition and position.
A memory watchdog kills the run if the PSS of all launched processes exceeds 12 GB or MemAvailable falls below 15 GiB.

Writes evidence/inputs/dixtral-torchrun-datapath-<split>.json; working files under .artifacts/outputs/dixtral-torchrun-datapath/.
passed = every batch composition the real run decodes (padding included) is decoded by the control with byte-identical
collated and model-input tensors, every real batch is covered exactly once, and no aggregated hypothesis comes from a
differently composed batch (final files identical). per_rank_assignment_identical is reported separately: the control's
rank p is not necessarily the real rank p (it pairs cuts, the Trainer pairs target-speaker inputs).
Not covered: NCCL (the real run gathers with all_gather_into_tensor, here gloo all_gather; both concatenate in rank order,
accelerate/utils/operations.py:331-349), GPU numerics, and the per-rank decoding order (each rank decodes independently,
generate is called with synced_gpus=False).
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dixtral_asr_runs import base, root, datasets, roster, run_paths, sha  # noqa: E402
from native_speaker_batches import speaker_pairs  # noqa: E402

RANKS, BATCH = 8, 2
PSS_LIMIT = 12 * 10**9
MIN_AVAILABLE = 15 * 2**30
SRC = root/'src/dixtral'
INSTRUMENTED = HERE/'instrumented_main.py'
WORK = root/'outputs/dixtral-torchrun-datapath'
PACKAGE_FILES = ['transformers/trainer.py', 'transformers/trainer_seq2seq.py', 'transformers/trainer_pt_utils.py',
                 'transformers/training_args.py', 'transformers/tokenization_mistral_common.py', 'accelerate/data_loader.py',
                 'accelerate/accelerator.py', 'accelerate/utils/operations.py', 'accelerate/state.py']

CODE_FACTS = [
    'src/train.py:140-145,283 (official 5f5a57f): eval datasets are LhotseLongFormDataset built by build_datasets; '
    'do_eval calls trainer.evaluate(eval_dataset=dict) with metric_key_prefix "test".',
    'src/data/local_datasets.py:120-127,359-374: one dataset item per (cut, speaker); len = cumulative speaker count; '
    'item idx -> cut searchsorted(to_index_mapping), speaker = sorted speakers[local index].',
    'src/data/local_datasets.py:438-443: each item carries idx = "<cut.id>,<speaker>"; features = the cut audio; stno_mask '
    'from the cut and speaker only.',
    'src/data/collators.py:41-45,160-165: input_ids/attention_mask/labels are right-padded to the longest row of the batch '
    '(pad_token_id 11 / 0 / -100); padding therefore depends on the batch partner.',
    'src/data/collators.py:166-170: idxs = tokenizer("<cut>,<speaker>", padding="longest"); MistralCommonTokenizer '
    'padding_side defaults to "left" (transformers/tokenization_mistral_common.py:205), observed "left" at runtime.',
    'configs/base.yaml training: per_device_eval_batch_size 2, eval_accumulation_steps 1, dataloader_num_workers 1, '
    'dataloader_prefetch_factor 1, remove_unused_columns false, no accelerator_config (defaults).',
    'transformers/trainer.py:1108-1111: _get_eval_sampler returns SequentialSampler if world_size <= 1, else None '
    '(the DataLoader then builds its default SequentialSampler).',
    'transformers/trainer.py:1019-1037: DataLoader(batch_size=eval_batch_size, sampler, drop_last=dataloader_drop_last '
    '(False), collate_fn) is passed to accelerator.prepare.',
    'transformers/trainer_pt_utils.py:1261-1287 + trainer.py:5220-5229: AcceleratorConfig defaults split_batches=False, '
    'dispatch_batches=None, even_batches=True, use_seedable_sampler=True -> DataLoaderConfiguration.',
    'accelerate/data_loader.py:1092-1096: dispatch_batches None -> False for a map-style dataset; 1197-1234: with '
    'num_processes != 1 the batch sampler is wrapped in BatchSamplerShard(num_processes, process_index, even_batches).',
    'accelerate/data_loader.py:218-234: BatchSamplerShard without split: rank p yields global batch idx when '
    'idx % num_processes == p, released once the round is complete.',
    'accelerate/data_loader.py:236-262: even_batches tail: the last partial round is completed with batches cut from '
    'initial_data (the items of the first num_processes batches), in order, starting at item 0.',
    'transformers/trainer_seq2seq.py:189: Seq2SeqTrainer.evaluate sets gather_function = accelerator.gather ("We don\'t '
    'want to drop samples in general"), so gather_for_metrics remainder truncation (accelerate/accelerator.py:2815-2833) '
    'is NOT used inside the evaluation loop; trainer.py:4509 resets it only after the loop.',
    'transformers/trainer.py:4469-4480,4499-4503: per step labels (idxs) and generated tokens are padded across '
    'processes (dim 1, -100), gathered from all ranks (every rank receives everything) and concatenated on CPU.',
    'accelerate/utils/operations.py:331-349: gather = all_gather_into_tensor (NCCL) or all_gather + cat (gloo); both '
    'concatenate in rank order, so gathered row i = step i//16, rank (i%16)//2, slot i%2.',
    'src/utils/evaluation.py:286,299-319: only the main process aggregates; rows whose (cut_id, spk_id) was already seen '
    'are skipped ("In DDP setup sampler can return the same session multiple times"): the FIRST occurrence wins.',
    'src/utils/evaluation.py:234-257,322-330: rank 0 alone writes wer/<session>/{tcp_wer_hyp,tc_orc_wer_hyp,ref}.json and '
    'all_session_wer.csv under <output_dir>/<prefix>/<step>; no per-rank files.',
    'transformers/trainer_seq2seq.py:305-306,327: generate(synced_gpus=False) without DeepSpeed ZeRO-3/FSDP: ranks decode '
    'independently, no collective inside generate.',
    'transformers/trainer.py:4378-4384 + accelerate/accelerator.py:1623: evaluation uses prepare_model(evaluation_mode=True), '
    'which does not wrap the model in DDP.',
]


def meminfo(key='MemAvailable'):
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith(key+':'):
            return int(line.split()[1])*1024


def tree(pids):
    children = {}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                ppid = int((p/'stat').read_text().rsplit(')', 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(p.name))
    out, todo = set(), list(pids)
    while todo:
        q = todo.pop()
        if q not in out:
            out.add(q)
            todo.extend(children.get(q, []))
    return out


def usage(pids):
    pss = rss = top = 0
    for q in pids:
        try:
            lines = Path(f'/proc/{q}/smaps_rollup').read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            if line.startswith('Pss:'):
                pss += int(line.split()[1])*1024
            elif line.startswith('Rss:'):
                r = int(line.split()[1])*1024
                rss += r
                top = max(top, r)
    return pss, rss, top


def run_group(jobs, parallel):
    """jobs: list of (name, argv, env, log). Runs them with a shared memory watchdog. Returns per-job results and peaks."""
    pending, active, results = list(jobs), {}, {}
    peak = dict(pss=0, rss_sum=0, max_process_rss=0, min_available=meminfo(), processes=0)
    aborted = None
    while pending or active:
        while pending and len(active) < parallel and not aborted:
            name, argv, env, log = pending.pop(0)
            stream = open(log, 'w')
            active[name] = (subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True),
                            stream, time.time())
        pids = tree([p.pid for p, _, _ in active.values()])
        pss, rss, top = usage(pids)
        available = meminfo()
        peak.update(pss=max(peak['pss'], pss), rss_sum=max(peak['rss_sum'], rss), max_process_rss=max(peak['max_process_rss'], top),
                    min_available=min(peak['min_available'], available), processes=max(peak['processes'], len(pids)))
        if (pss > PSS_LIMIT or available < MIN_AVAILABLE) and not aborted:
            aborted = dict(pss=pss, available=available, unix=time.time())
            for p, _, _ in active.values():
                os.killpg(p.pid, signal.SIGKILL)
        for name in list(active):
            p, stream, started = active[name]
            if p.poll() is not None:
                stream.close()
                results[name] = dict(returncode=p.returncode, seconds=round(time.time()-started, 1))
                del active[name]
        if aborted:
            pending.clear()
        time.sleep(0.5)
    return results, peak, aborted


def hydra_args(cutset, out):
    # recipes/dixtral_asr.sh, mode asr, CPU branch (CUDA_VISIBLE_DEVICES empty adds +training.use_cpu=true).
    return ['+decode=qa_ft', f'model.dixtral_base_model={root}/models/dixtral', 'model.dixtral_load_fddt_from=null',
            '+model.skip_reinit=true', f'data.dev_cutsets=[{cutset}]', f'data.eval_cutsets=[{cutset}]',
            'training.save_visualizations=false', '+training.report_to=[]', '+training.use_cpu=true',
            f'training.output_dir={out}/decode', f'hydra.run.dir={out}/hydra']


def environment(records):
    return dict(os.environ, CUDA_VISIBLE_DEVICES='', MANIFEST_DIR=str(root/'data/manifests'), MUSAN_ROOT=str(root/'data'),
                HF_HUB_OFFLINE='1', WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', OMP_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{SRC}:{SRC}/src',
                DATAPATH_OFFICIAL_SRC=str(SRC), DATAPATH_RECORDS=str(records))


def single_job(name, cutset, out, python):
    env = environment(out/'records')
    env['EXPERIMENT_PATH'] = str(out)
    return (name, ['nice', '-n', '10', str(python), str(INSTRUMENTED)] + hydra_args(cutset, out), env, out/'run.log')


def read_steps(records, rank):
    return [json.loads(line) for line in (records/f'rank-{rank}-steps.jsonl').read_text().splitlines()]


def session_files(out):
    score, = list((out/'decode').rglob('all_session_wer.csv'))
    files = {}
    for folder in sorted((score.parent/'wer').iterdir()):
        files[folder.name] = {f: sha(folder/f) for f in ['ref.json', 'tcp_wer_hyp.json', 'tc_orc_wer_hyp.json']}
    return score, files


def csv_totals(score):
    import csv
    with score.open() as stream:
        rows = list(csv.DictReader(stream))
    return len(rows), sum(int(r['cp_errors']) for r in rows), sum(int(r['cp_length']) for r in rows)


def git_state():
    head = subprocess.check_output(['git', '-C', str(SRC), 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(['git', '-C', str(SRC), 'status', '--porcelain', '--untracked-files=all'], text=True)
    clean = subprocess.run(['git', '-C', str(SRC), 'diff', '--quiet', 'HEAD', '--', 'src', 'configs']).returncode == 0
    return dict(commit=head, porcelain=status.splitlines(), src_configs_clean=clean)


def config_diff(a, b, prefix=''):
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, '<absent>'), b.get(k, '<absent>')
        if isinstance(x, dict) and isinstance(y, dict):
            out += config_diff(x, y, prefix+k+'.')
        elif x != y:
            out.append(dict(key=prefix+k, gpu_decode=x, this_run=y))
    return out


def lean(info):
    return {k: v for k, v in info.items() if k not in ('sampler_batches', 'sampler_batch_items')}


def write_cutset(path, cuts):
    # The serialization of tools/dixtral_launcher_control.py:44-46.
    with gzip.open(path, 'wt') as stream:
        for c in cuts:
            stream.write(json.dumps(c)+'\n')
    return hashlib.sha256(gzip.open(path).read()).hexdigest()


def signature(step):
    return dict(collated=step['collated'], model_inputs_sha256=step['generate']['model_inputs_sha256'],
                model_inputs=step['generate']['model_inputs'], generate_kwargs=step['generate']['generate_kwargs'])


def check(key, limit=None):
    started, available_at_start = time.time(), meminfo()
    protocol = json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())
    spec = protocol['table_3'][datasets[key]]
    manifest = root/'data/manifests'/spec['manifest']
    assert sha(manifest) == spec['cutset_sha256']
    cuts = roster(manifest)[:limit]
    stored_folder, venv = run_paths(key, False, True)   # the environment the scored run and the control use
    python, torchrun = venv/'bin/python', venv/'bin/torchrun'
    site = next((venv/'lib').glob('python*/site-packages'))
    first_install = next((root/'env/dixtral-gpu/lib').glob('python*/site-packages'))
    packages = {f: dict(sha256=sha(site/f), same_as_env_dixtral_gpu=sha(site/f) == sha(first_install/f)) for f in PACKAGE_FILES}
    git_before = git_state()
    assert git_before['commit'] == json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit']
    assert git_before['src_configs_clean']
    name = key if limit is None else f'{key}-first{limit}-probe'
    work = WORK/f'{name}-{time.strftime("%Y%m%d-%H%M%S")}'
    work.mkdir(parents=True)
    run_cutset = manifest
    if limit is not None:
        run_cutset = work/'prefix.jsonl.gz'
        write_cutset(run_cutset, cuts)

    # 1. The control's shards, as tools/dixtral_launcher_control.py builds them (lines 36, 43-50).
    cut_pairs = [cuts[i:i + BATCH] for i in range(0, len(cuts), BATCH)]
    shards = [[c for b in cut_pairs[p::RANKS] for c in b] for p in range(RANKS)]
    control_written = {}
    for p, shard in enumerate(shards):
        (work/f'control-shard-{p}').mkdir()
        mine = write_cutset(work/f'control-shard-{p}'/'reference.jsonl.gz', shard)
        if limit is not None:
            continue
        for theirs in sorted((root/'outputs'/f'dixtral-launcher-control-{stored_folder.name}'/f'rank-{p}').glob('attempt-*/reference.jsonl.gz')):
            row = dict(path=str(theirs), decompressed_sha256_equal=mine == hashlib.sha256(gzip.open(theirs).read()).hexdigest())
            decoded = list((theirs.parent/'decode').rglob('all_session_wer.csv'))
            if decoded:
                row['gpu_decode_ref_json'] = {f.parent.name: sha(f) for f in (decoded[0].parent/'wer').glob('*/ref.json')}
            control_written.setdefault(p, []).append(row)
    expected_items = [f'{a},{b}' for pair in speaker_pairs(cuts) for a, b in pair]
    global_batches = [expected_items[i:i + BATCH] for i in range(0, len(expected_items), BATCH)]

    # 2. Control shard 0 alone: memory of one process tree.
    results, single_peak, aborted = run_group([single_job('control-shard-0', work/'control-shard-0/reference.jsonl.gz',
                                                          work/'control-shard-0', python)], 1)
    assert not aborted and results['control-shard-0']['returncode'] == 0, (results, aborted)
    estimate = int(1.2 * RANKS * single_peak['pss'] + 0.5e9)
    available = meminfo()
    if estimate > PSS_LIMIT or available - estimate < MIN_AVAILABLE:
        raise SystemExit(f'8-process estimate {estimate/1e9:.1f} GB with MemAvailable {available/1e9:.1f} GB: not launched')

    # 3. The real launcher, 8 processes.
    real = work/'torchrun-8'
    real.mkdir()
    env = environment(real/'records')
    env['EXPERIMENT_PATH'] = str(real)
    argv = ['nice', '-n', '10', str(torchrun), '--standalone', '--nnodes=1', f'--nproc-per-node={RANKS}',
            '--log-dir', str(real/'torchrun-logs'), '--redirects', '3', str(INSTRUMENTED)] + hydra_args(run_cutset, real)
    real_results, real_peak, real_aborted = run_group([('torchrun-8', argv, env, real/'run.log')], 1)
    assert not real_aborted and real_results['torchrun-8']['returncode'] == 0, (real_results, real_aborted)

    # 4. The other control shards, one process each.
    jobs = [single_job(f'control-shard-{p}', work/f'control-shard-{p}/reference.jsonl.gz', work/f'control-shard-{p}', python)
            for p in range(1, RANKS)]
    shard_results, shard_peak, shard_aborted = run_group(jobs, 4)
    assert not shard_aborted and all(r['returncode'] == 0 for r in shard_results.values()), (shard_results, shard_aborted)
    results.update(shard_results)
    git_after = git_state()

    # 5a. Batch composition.
    real_steps = {r: read_steps(real/'records', r) for r in range(RANKS)}
    real_loader = {r: json.loads((real/'records'/f'rank-{r}-dataloader.json').read_bytes()) for r in range(RANKS)}
    control_steps = {p: read_steps(work/f'control-shard-{p}'/'records', 0) for p in range(RANKS)}
    control_loader = {p: json.loads((work/f'control-shard-{p}'/'records'/'rank-0-dataloader.json').read_bytes()) for p in range(RANKS)}
    for r in range(RANKS):   # the batches the model saw are the sampler's batches
        assert [s['items'] for s in real_steps[r]] == real_loader[r]['sampler_batch_items']
    for p in range(RANKS):
        assert [s['items'] for s in control_steps[p]] == control_loader[p]['sampler_batch_items']
    steps_per_rank = {len(real_steps[r]) for r in range(RANKS)}
    assert len(steps_per_rank) == 1
    n_steps = steps_per_rank.pop()
    real_by_position, extra = {}, []
    for st in range(n_steps):
        for r in range(RANKS):
            g = st*RANKS + r   # BatchSamplerShard deals global batch g to rank g % 8 at step g // 8
            items = real_steps[r][st]['items']
            kind = 'natural' if g < len(global_batches) and items == global_batches[g] else (
                'completed_incomplete_batch' if g < len(global_batches) else 'even_batches_padding')
            real_by_position[(r, st)] = dict(g=g, kind=kind)
            if kind != 'natural':
                extra.append(dict(rank=r, step=st, global_index=g, kind=kind, items=items,
                                  natural=global_batches[g] if g < len(global_batches) else None))
    control_by_items = {}
    for p in range(RANKS):
        for s in control_steps[p]:
            control_by_items.setdefault(tuple(s['items']), []).append(dict(shard=p, step=s['step'], signature=signature(s)))
    real_occurrences = {}
    for r in range(RANKS):
        for s in real_steps[r]:
            real_occurrences.setdefault(tuple(s['items']), []).append(dict(rank=r, step=s['step'], signature=signature(s),
                                                                          kind=real_by_position[(r, s['step'])]['kind']))
    natural_seen = sorted(list(k) for k, v in real_occurrences.items() if any(o['kind'] == 'natural' for o in v))
    round_robin_holds = all(real_by_position[(r, st)]['kind'] == 'natural' for r in range(RANKS) for st in range(n_steps)
                            if real_by_position[(r, st)]['g'] < len(global_batches) - 1) and natural_seen == sorted(
                                b for b in global_batches if len(b) == BATCH)
    batch_rows, mismatches = [], []
    for items, occ in real_occurrences.items():
        ctl = control_by_items.get(items, [])
        same = len(ctl) == 1 and all(o['signature'] == ctl[0]['signature'] for o in occ)
        if not same:
            mismatches.append(dict(items=list(items), real=[dict(rank=o['rank'], step=o['step'], kind=o['kind']) for o in occ],
                                   control=[dict(shard=c['shard'], step=c['step']) for c in ctl]))
        batch_rows.append(dict(items=list(items), real=[dict(rank=o['rank'], step=o['step'], kind=o['kind']) for o in occ],
                               control=[dict(shard=c['shard'], step=c['step']) for c in ctl],
                               model_inputs_sha256=occ[0]['signature']['model_inputs_sha256'],
                               control_model_inputs_sha256=ctl[0]['signature']['model_inputs_sha256'] if ctl else None,
                               identical=same))
    unused_control = [dict(items=list(k), control=[dict(shard=c['shard'], step=c['step']) for c in v])
                      for k, v in control_by_items.items() if k not in real_occurrences]
    for row in extra:
        occ = real_occurrences[tuple(row['items'])]
        natural = [o for o in occ if o['kind'] == 'natural']
        row['same_composition_as_natural_batch'] = [dict(rank=o['rank'], step=o['step']) for o in natural]
        row['identical_inputs_to_natural_batch'] = bool(natural) and all(o['signature'] == natural[0]['signature'] for o in occ)
        row['items_already_decoded_elsewhere'] = [i for i in row['items'] if any(
            i in real_steps[o_r][o_s]['items'] for (o_r, o_s), pos in real_by_position.items()
            if pos['kind'] == 'natural' and (o_r, o_s) != (row['rank'], row['step']))]
    per_rank = []
    for r in range(RANKS):
        real_list = [s['items'] for s in real_steps[r]]
        natural_list = [s['items'] for s in real_steps[r] if real_by_position[(r, s['step'])]['kind'] == 'natural']
        ctl_list = [s['items'] for s in control_steps[r]]
        per_rank.append(dict(rank=r, real_batches=real_list, control_shard_batches=ctl_list, real_steps=len(real_list),
                             control_steps=len(ctl_list), identical=real_list == ctl_list,
                             identical_without_extra_batches=natural_list == ctl_list,
                             real_last_step=dict(end_of_dataloader=real_steps[r][-1]['end_of_dataloader'],
                                                 remainder=real_steps[r][-1]['remainder'])))
    every_real_batch_in_control_once = not mismatches and all(len(v) == 1 for v in control_by_items.values())

    # 5c. Aggregation on the main process and the final files.
    gathered = json.loads((real/'records'/'rank-0-gathered.json').read_bytes())
    rows = gathered['gathered_rows']
    per_step = RANKS*BATCH

    def origin(i):
        return (i % per_step)//BATCH, i // per_step, i % BATCH

    provenance_ok = len(rows) == n_steps*per_step and all(
        row['label'] == real_steps[origin(i)[0]][origin(i)[1]]['items'][origin(i)[2]] and
        row['hypothesis'] == real_steps[origin(i)[0]][origin(i)[1]]['generate']['dummy_hypotheses'][origin(i)[2]]
        for i, row in enumerate(rows))
    duplicate_rows = {label: [dict(row=i, rank=origin(i)[0], step=origin(i)[1], slot=origin(i)[2],
                                   batch_kind=real_by_position[origin(i)[:2]]['kind'], hypothesis=rows[i]['hypothesis']) for i in idx]
                      for label, idx in gathered['duplicate_labels'].items()}
    kept, seen = [], set()
    for i, row in enumerate(rows):
        if row['label'] not in seen:   # src/utils/evaluation.py:305-307, the first occurrence wins
            seen.add(row['label'])
            r, st, slot = origin(i)
            kept.append([row['label'], r, st, slot, real_by_position[(r, st)]['kind'], row['hypothesis']])
    kept_from_extra = [k for k in kept if k[4] != 'natural']
    real_score, real_files = session_files(real)
    control_files, control_totals = {}, [0, 0, 0]
    for p in range(RANKS):
        score, files = session_files(work/f'control-shard-{p}')
        assert not set(files) & set(control_files)
        control_files.update(files)
        control_totals = [a + b for a, b in zip(control_totals, csv_totals(score))]
    differing_sessions = sorted(s for s in set(real_files) | set(control_files) if real_files.get(s) != control_files.get(s))
    for p, attempts in control_written.items():   # the control's own GPU decodes of this shard, where they exist
        for info in attempts:
            gpu = info.pop('gpu_decode_ref_json', None)
            if gpu is None:
                continue
            _, mine = session_files(work/f'control-shard-{p}')
            info['gpu_decode_sessions'] = len(gpu)
            info['gpu_decode_ref_json_equal_to_this_cpu_run'] = gpu == {k: v['ref.json'] for k, v in mine.items()}
            theirs = Path(info['path']).parent/'hydra/.hydra/config.yaml'
            ours = work/f'control-shard-{p}'/'hydra/.hydra/config.yaml'
            info['hydra_config_differences_vs_this_cpu_run'] = config_diff(yaml.safe_load(theirs.read_bytes()), yaml.safe_load(ours.read_bytes()))
    aggregation = dict(
        gather_function='accelerator.gather (transformers/trainer_seq2seq.py:189): no remainder truncation in the loop',
        gathered_rows=len(rows), dataset_items=gathered['dataset_length'], extra_rows=len(rows) - gathered['dataset_length'],
        predictions_shape=gathered['predictions_shape'], label_ids_shape=gathered['label_ids_shape'],
        row_order='row i = step i//16, rank (i%16)//2, slot i%2', row_provenance_matches_rank_step_records=provenance_ok,
        duplicate_items=duplicate_rows, duplicates_with_differing_hypotheses=gathered['duplicates_with_differing_hypotheses'],
        kept_rows_in_dataset_order=[k[0] for k in kept] == expected_items,
        kept_rows_from_extra_batches=kept_from_extra,
        sessions_real=len(real_files), sessions_control=len(control_files),
        n_sessions_with_differing_files=len(differing_sessions), sessions_with_differing_files=differing_sessions[:50],
        real_csv=dict(zip(['rows', 'cp_errors', 'cp_length'], csv_totals(real_score))),
        control_csv=dict(zip(['rows', 'cp_errors', 'cp_length'], control_totals)),
        aggregating_ranks=sorted(int(f.name.split('-')[1]) for f in (real/'records').glob('rank-*-gathered.json')),
        files_outside_wer=sorted(str(f.relative_to(real)) for f in (real/'decode').rglob('*') if f.is_file() and 'wer' not in f.parts),
        kept_rows=dict(columns=['item', 'rank', 'step', 'slot', 'batch_kind', 'dummy_hypothesis'], rows=kept))
    no_replacement = (provenance_ok and not kept_from_extra and not gathered['duplicates_with_differing_hypotheses']
                      and not differing_sessions and len(real_files) == len(control_files) == len(cuts)
                      and aggregation['kept_rows_in_dataset_order'])
    extra_identical = all(row['identical_inputs_to_natural_batch'] for row in extra)
    passed = bool(every_real_batch_in_control_once and not unused_control and extra_identical and no_replacement)
    finished = time.time()
    record = dict(
        split=key, condition=datasets[key], manifest=str(manifest), manifest_sha256=spec['cutset_sha256'],
        probe_first_cuts=limit, run_cutset=str(run_cutset), cuts=len(cuts), target_speaker_items=len(expected_items),
        global_batches=len(global_batches), world_size=RANKS, per_device_eval_batch_size=BATCH, steps_per_rank=n_steps,
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(started)),
        finished=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(finished)), started_unix=started, finished_unix=finished,
        tool=dict(check_py=str(Path(__file__).resolve()), check_py_sha256=sha(Path(__file__).resolve()),
                  instrumented_main=str(INSTRUMENTED), instrumented_main_sha256=sha(INSTRUMENTED),
                  control_tool=str(base/'tools/dixtral_launcher_control.py'), control_tool_sha256=sha(base/'tools/dixtral_launcher_control.py'),
                  recipe_sha256=sha(base/'recipes/dixtral_asr.sh'), work=str(work)),
        runtime=dict(python=str(python), torchrun=str(torchrun), packages=packages, official_tree_before=git_before,
                     official_tree_after=git_after, torchrun_argv=argv, real_rank_view=lean(real_loader[0]),
                     real_rank_views=[dict(rank=r, process_index=real_loader[r]['process_index'], backend=real_loader[r]['backend'],
                                           batches=len(real_loader[r]['sampler_batches']), len_dataloader=real_loader[r]['len_dataloader'])
                                      for r in range(RANKS)],
                     control_view=lean(control_loader[0]), exit=dict(real=real_results, control=results),
                     memory=dict(note='pss = proportional set size summed over every launched process (ranks, DataLoader workers, '
                                      'torchrun agent); rss_sum double-counts pages shared between processes',
                                 available_at_start=available_at_start, single_process_tree=single_peak, estimate_for_8=estimate,
                                 torchrun_8=real_peak, control_shards=shard_peak, pss_limit=PSS_LIMIT, min_available_limit=MIN_AVAILABLE)),
        code_facts=CODE_FACTS,
        control_shards_written_by_control=control_written,
        a_batch_composition=dict(
            control_rule='rank p decodes cut pairs p, p+8, ... (tools/dixtral_launcher_control.py:43,49); its single-process '
                         'decode then pairs the shard\'s target-speaker items in order',
            real_rule_observed='global batch g (consecutive pair of target-speaker items) on rank g % 8 at step g // 8',
            round_robin_of_item_pairs_holds=round_robin_holds,
            extra_batches=extra, n_extra_batches=len(extra),
            per_rank=per_rank,
            per_rank_assignment_identical=dict(including_extra=all(r['identical'] for r in per_rank),
                                               excluding_extra=all(r['identical_without_extra_batches'] for r in per_rank)),
            every_real_batch_composition_in_control_exactly_once=every_real_batch_in_control_once,
            control_batches_the_real_run_never_decodes=unused_control, mismatching_batches=mismatches[:50]),
        b_input_hashes=dict(n_batch_compositions=len(batch_rows), n_identical=sum(b['identical'] for b in batch_rows),
                            all_identical=not mismatches, extra_batches_identical_to_natural=extra_identical, batches=batch_rows),
        c_aggregation=aggregation,
        passed=passed,
        passed_definition='every batch composition the real 8-process run decodes (extra batches included) is decoded exactly once '
                          'by the control with byte-identical collated and model-input tensors, the control decodes no batch the real '
                          'run does not, and every aggregated hypothesis comes from a natural batch (final per-session files identical)',
    )
    out = base/'evidence/inputs'/f'dixtral-torchrun-datapath-{name}.json'
    out.write_text(json.dumps(record, indent=1)+'\n')
    print(name, 'batches', len(batch_rows), 'identical', record['b_input_hashes']['n_identical'], 'extra', len(extra),
          'per-rank identical', record['a_batch_composition']['per_rank_assignment_identical'], 'differing sessions',
          len(differing_sessions), 'kept from extra', len(kept_from_extra), 'passed', passed, flush=True)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        if arg.startswith('probe:'):   # probe:<split>:<first N cuts>
            _, key, n = arg.split(':')
            check(key, int(n))
        else:
            check(arg)
