"""DiCoW: the one batch in which a single process differs from the release's 8-process launcher (PROTOCOL.md, registered
2026-11-29 00:08). Oracle conditions, and (registered 2026-11-29 17:18) the DiariZen-segment conditions.

    python3 tools/dicow_launcher_batch.py RUN --installation a|b

The release decodes with `torchrun --nproc-per-node=8` at per-device batch 2. With the pinned transformers 4.55 / accelerate 1.8.1
(measured for Dixtral with a real 8-process run, evidence/inputs/dixtral-torchrun-datapath-*.json), consecutive pairs of
(cut, speaker) items are dealt round-robin, an incomplete last batch is completed with item 0, and the first occurrence of an item
is kept (src/utils/evaluation.py:257-260). With an even item count a single process forms exactly the same batches; with an odd
count N, item N-1 is decoded alone here but together with item 0 under 8 GPUs. This tool:
1. counts the condition's items (speakers sorted per cut, src/data/local_datasets.py:118); even -> nothing to do;
2. otherwise forms that batch from unmodified cuts with one official src/main.py process: the cut list [P, last, first], where P
   is the first cut with an odd number of speakers when the last cut's count is even (none when it is odd), so the last cut's last
   item and the first cut's first item form one batch;
3. compares that item's hypothesis (its speaker's segments of the session's tcp_wer_hyp.json) with the one of the installation's
   whole-condition official decode (evidence/inputs/dicow-official-tree-condition-<a|b>-RUN.json);
4. if they differ, re-scores that session with the release's calc_wer (src/utils/evaluation.py, collar 5) using the 8-process
   hypothesis for that speaker, and reports the condition's tcpWER with that session replaced. Both values are reported.
DiariZen-segment conditions (`-diar` runs): with `data.use_diar` the dataset is built from the diarization cut set, so the items are
the estimated speakers of the cut set the installation's official segment driver made (its passed record,
evidence/inputs/dicow-official-diarizen-driver[-b]-RUN.json, the one the whole-condition decode read); the mini decode gets that
cut list plus the reference cuts with the same ids and runs `+decode=dicow_v3_beam_joint_diar`. Everything else is the same.
Writes evidence/inputs/dicow-launcher-batch[-b]-RUN.json.
A mini decode that already ran (exit 0) for the same mini cut list is reused, never repeated (fixed 2026-11-29 20:00, after the
first differing case, AMI SDM oracle a: the re-score's JSON printing failed on a path column and the 8-process value was then
computed with that session counted as 0/0; now the re-score result is printed with default=str, the 8-process value is reported
only when the re-score succeeded, and a superseded record is kept next to its attempt).
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dicow_runs import conditions as registered, reference_path  # noqa: E402

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
SIDE = dict(a=('dicow-official-torch270', root/'src/ts-asr-pristine-4f100c039dd1'), b=('dicow-official-torch270-b', root/'src/ts-asr-pristine-4f100c039dd1-b'))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run')
parser.add_argument('--installation', choices=SIDE, default='a')
args = parser.parse_args()
assert '-oracle' in args.run or '-diar' in args.run, 'oracle or DiariZen-segment conditions only'
env_name, pristine = SIDE[args.installation]
split = args.run.removeprefix('dicow-').split('-oracle')[0].split('-diar')[0]
spec, = [c for c in registered if c[1] == split]
manifest = reference_path(spec[5])
diar = None
if '-diar' in args.run:  # the cut set of this installation's passed official segment driver
    driver = json.loads((base/'evidence/inputs'/f"dicow-official-diarizen-driver{'-b' if args.installation == 'b' else ''}-{args.run}.json").read_bytes())
    assert driver.get('passed') is True and driver.get('installation') == args.installation, 'no passed segment-driver record'
    diar = Path(driver['diar_manifest'])
    assert sha(diar) == driver['diar_manifest_sha256'], 'driver cut set changed'
references = [json.loads(line) for line in gzip.open(manifest, 'rt')]
cuts = [json.loads(line) for line in gzip.open(diar, 'rt')] if diar else references
assert [c['id'] for c in cuts] == [c['id'] for c in references], 'diarization cut ids != the condition manifest'
def speakers(c):
    sups = c.get('supervisions') or [s for t in c.get('tracks', []) for s in t.get('cut', {}).get('supervisions', [])]
    return sorted({s['speaker'] for s in sups})
uid = lambda c: c['id'] if c['type'] == 'MixedCut' else c['recording']['id']
counts = [len(speakers(c)) for c in cuts]
n = sum(counts)
label = 'dicow-launcher-batch' + ('-b' if args.installation == 'b' else '')
out_record = base/'evidence/inputs'/f'{label}-{args.run}.json'
record = dict(run=args.run, installation=args.installation, items=n, odd=n % 2 == 1, tool_sha256=sha(__file__), started_unix=time.time())
if diar:
    record.update(diar_manifest=str(diar), diar_manifest_sha256=sha(diar))
if n % 2 == 0:
    record.update(needed=False, passed=True, note='even item count: one process forms exactly the 8-process batches')
    out_record.write_text(json.dumps(record, indent=1)+'\n'); print(args.run, args.installation, 'even', n); sys.exit(0)
first, last = cuts[0], cuts[-1]
prefix = [] if counts[-1] % 2 == 1 else [next(c for c, k in zip(cuts[1:-1], counts[1:-1]) if k % 2 == 1)]
mini = prefix + [last, first]
k_p = sum(len(speakers(c)) for c in prefix)
pair = (k_p + len(speakers(last)) - 1, k_p + len(speakers(last)))
assert pair[0] % 2 == 0, 'construction does not pair the last item with item 0'
target_speaker = speakers(last)[-1]
official = json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{args.installation}-{args.run}.json').read_bytes())
assert official.get('returncode') == 0 and official.get('per_session_sums_agree_with_main_py') is True, 'no passed whole-condition decode'
assert official.get('diarization_manifest_sha256') == (sha(diar) if diar else None), 'the whole-condition decode read another cut set'
out = root/'outputs'/f'dicow-launcher-batch-{args.installation}-{split}'
by_id = {c['id']: c for c in references}
mini_lines = [json.dumps(by_id[c['id']] if diar else c) for c in mini]
diar_lines = [json.dumps(c) for c in mini] if diar else None
previous = json.loads(out_record.read_bytes()) if out_record.is_file() else {}
reuse = None
if previous.get('returncode') == 0 and previous.get('attempt') and Path(previous['attempt']).is_dir():
    old = Path(previous['attempt'])
    same = gzip.open(old/'mini.jsonl.gz', 'rt').read().splitlines() == mini_lines
    if diar:
        same = same and (old/'mini-diar.jsonl.gz').is_file() and gzip.open(old/'mini-diar.jsonl.gz', 'rt').read().splitlines() == diar_lines
    if same and next((old/'decode').rglob('wer'), None) is not None:
        reuse = old
if reuse is not None:  # the mini decode already ran for exactly this cut list: reuse it, no GPU
    attempt = reuse
    (attempt/f"record-superseded-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(previous, indent=1)+'\n')
    mini_path, mini_diar = attempt/'mini.jsonl.gz', (attempt/'mini-diar.jsonl.gz' if diar else None)
else:
    attempt = out/f"attempt-{len(list(out.glob('attempt-*')))+1:03d}"
    (attempt/'decode').mkdir(parents=True)
    mini_path = attempt/'mini.jsonl.gz'
    with gzip.open(mini_path, 'wt') as stream:
        for line in mini_lines:
            stream.write(line+'\n')
    if diar:  # the diarization cut list in that order; the reference cuts above have the same ids
        mini_diar = attempt/'mini-diar.jsonl.gz'
        with gzip.open(mini_diar, 'wt') as stream:
            for line in diar_lines:
                stream.write(line+'\n')
python = str(root/'env'/env_name/'bin/python')
command = [python, str(pristine/'src/main.py'), '+decode=dicow_v3_beam_joint'+('_diar' if diar else ''), f'model.whisper_model={root}/models/dicow',
           f'data.train_cutsets=[{mini_path}]', f'data.dev_cutsets=[{mini_path}]', f'data.eval_cutsets=[{mini_path}]',
           'training.save_visualizations=false', 'training.do_train=false', 'training.decode_only=true']
if diar:  # as tools/dicow_official_tree_check.py does for the whole condition
    command += [f'data.dev_diar_cutsets=[{mini_diar}]', f'data.eval_diar_cutsets=[{mini_diar}]']
env = dict(os.environ, PYTHONPATH=f'{pristine}/src:{pristine}', HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root/'hub'), WANDB_MODE='disabled',
           MANIFEST_DIR=str(root/'data/manifests'), MANIFEST_DIR_DIAR=str(root/'data/manifests-diar'), EXPERIMENT_PATH=str(attempt/'decode'),
           MUSAN_ROOT=str(root/'data'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
for key in ('DICOW_CUDA_MEMORY_FRACTION', 'REPRO_CUDA_MEMORY_FRACTION', 'DICOW_BATCH_CHECKPOINTS', 'DICOW_CACHE_CUT_FEATURES'):
    env.pop(key, None)
if reuse is not None:
    code = previous['returncode']
    record.update(reused_decode=str(attempt), reused_decode_finished=previous.get('finished'))
else:
    with (attempt/'decode.log').open('x') as log:
        code = subprocess.run(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *command],
                              cwd=attempt/'decode', env=env, stdout=log, stderr=subprocess.STDOUT).returncode
session = uid(last)
mini_dir = next((attempt/'decode').rglob(f'wer/{session}'), None)
full_dir = next(Path(official['official_attempt']).joinpath('decode').rglob(f'wer/{session}'), None)
pick = lambda d: [s for s in json.loads((d/'tcp_wer_hyp.json').read_bytes()) if s['speaker'] == target_speaker] if d else None
eight, single = pick(mini_dir), pick(full_dir)
identical = code == 0 and eight is not None and eight == single
record.update(needed=True, prefix=[uid(c) for c in prefix], mini_cuts=[uid(c) for c in mini], mini_manifest_sha256=sha(mini_path),
              mini_diar_manifest_sha256=sha(mini_diar) if diar else None,
              batch_in_mini=list(pair), batch_items=[f'{session}:{target_speaker}', f'{uid(first)}:{speakers(first)[0]}'],
              official_env=env_name, official_command=command, attempt=str(attempt), returncode=code,
              segments=[len(eight or []), len(single or [])], identical_to_single_process=identical)
if code == 0 and eight is not None and not identical:
    # re-score that session with the release's calc_wer, the 8-process hypothesis for the target speaker
    work = attempt/f"rescore-{time.strftime('%Y%m%d-%H%M%S')}"/session
    shutil.copytree(full_dir, work)
    hyp = [s for s in json.loads((full_dir/'tcp_wer_hyp.json').read_bytes()) if s['speaker'] != target_speaker] + eight
    (work/'tcp_wer_hyp.json').write_text(json.dumps(sorted(hyp, key=lambda s: (s['start_time'], s['speaker']))))
    script = ("import sys, json; sys.path[:0]=[sys.argv[1]+'/src', sys.argv[1]]\n"
              "from utils.evaluation import calc_wer\nfrom pathlib import Path\nd=Path(sys.argv[2])\n"
              "df=calc_wer(d, d/'tcp_wer_hyp.json', d/'tc_orc_wer_hyp.json', d/'ref.json', collar=5, save_visualizations=False, metrics_list=['tcp_wer'])\n"
              "print(json.dumps(df.to_dict(orient='records'), default=str))\n")
    done = subprocess.run([python, '-c', script, str(pristine), str(work)], capture_output=True, text=True, env=env)
    rows = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else []
    record.update(rescore_returncode=done.returncode, rescore_folder=str(work), rescore_stderr_tail=done.stderr[-2000:],
                  session_single_process=official['sessions'][session], tcpWER_percent_single_process=official['tcpWER_percent'])
    if done.returncode == 0 and rows:
        errors = sum(int(float(r['tcp_errors'])) for r in rows); length = sum(int(float(r['tcp_length'])) for r in rows)
        sessions = dict(official['sessions']); sessions[session] = [errors, length]
        total = [sum(v[0] for v in sessions.values()), sum(v[1] for v in sessions.values())]
        record.update(session_eight_process=[errors, length], tcpWER_percent_eight_process=100*total[0]/total[1])
    else:
        record['rescore_returncode'] = done.returncode or 1  # no rows: the re-score did not succeed
record.update(passed=bool(code == 0 and eight is not None and (identical or record.get('rescore_returncode') == 0)),
              finished=time.strftime('%Y-%m-%d %H:%M:%S'))
out_record.write_text(json.dumps(record, indent=1)+'\n')
print(args.run, args.installation, 'items', n, 'batch', record['batch_items'], 'identical', identical,
      record.get('tcpWER_percent_eight_process', ''), flush=True)
sys.exit(0 if record['passed'] else 1)
