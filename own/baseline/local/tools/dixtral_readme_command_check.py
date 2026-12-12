"""Dixtral: decode stored groups with the README command and its own model-load path, and compare with our runs.

    python3 tools/dixtral_readme_command_check.py [--tag T] [--extra KEY=VALUE ...] RUN GROUP[+GROUP...] [RUN GROUP ...]

README.md:199-205 decodes with `+decode=qa_ft`, which builds the model from mistralai/Voxtral-Mini-3B-2507, preloads the
FDDT tensors of BUT-FIT/DiCoW_v3_3_large and then loads BUT-FIT/Dixtral_QA (`reinit_from`).  Our scored runs load the
Dixtral_QA snapshot directly (`model.dixtral_base_model=<snapshot> model.dixtral_load_fddt_from=null +model.skip_reinit=true`).
Here the unmodified source tree runs with NO model override: the three repositories resolve by their hub ids from the
offline cache .artifacts/hub-official-dixtral.  Only the evaluation cutset is restricted to the stored group and logging
is switched off, as in the scored runs; one process instead of `torchrun --nproc-per-node=8` (one GPU here).
For every recording the reference and hypothesis files and the error counts are compared with the stored group.
Several stored groups joined by '+' are decoded in one call (their cutsets concatenated in order).  --extra adds hydra
overrides (for example the paper-period profile training.generation_max_length=2000 training.per_device_eval_batch_size=4)
and --tag names the evidence file, so a changed profile never overwrites the plain README check.
Both GPU leases are held while it runs (the model needs about 12 GiB).  Writes evidence/inputs/dixtral-readme-command-check[-TAG].json.
"""
import argparse
import gzip
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/dixtral'
assert not subprocess.check_output(['git', '-C', str(source), 'status', '--short'], text=True).strip()
commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
assert commit == json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit']
python = Path('/dev/shm')/f'dixtral-torch210-{os.getuid()}'/'venv/bin/python'
parser = argparse.ArgumentParser()
parser.add_argument('--tag', default='')
parser.add_argument('--extra', action='append', default=[])
parser.add_argument('pairs', nargs='+')
args = parser.parse_args()
pairs = list(zip(args.pairs[0::2], args.pairs[1::2]))
assert pairs and len(args.pairs) % 2 == 0 and all('=' in e for e in args.extra)
rows = []
for run, group in pairs:
    productions = []
    for name in group.split('+'):
        found, = [p for p in (root/'outputs'/run/name).glob('attempt-*') if (p/'completed.json').is_file()]
        productions.append(found)
    out = root/'outputs/dixtral-readme-command-check'/(f'{run}-{group}'+(f'-{args.tag}' if args.tag else ''))
    attempt = out/f"attempt-{len(list(out.glob('attempt-*')))+1:03d}"
    attempt.mkdir(parents=True)
    if len(productions) == 1:
        reference = productions[0]/'reference.jsonl.gz'
    else:
        reference = attempt/'reference.jsonl.gz'
        with gzip.open(reference, 'wt') as stream:
            for production in productions:
                with gzip.open(production/'reference.jsonl.gz', 'rt') as part:
                    stream.write(part.read())
    command = [str(python), str(source/'src/main.py'), '+decode=qa_ft', f'data.dev_cutsets=[{reference}]', f'data.eval_cutsets=[{reference}]',
               'training.save_visualizations=false', '+training.report_to=[]', *args.extra,
               f'training.output_dir={attempt}/decode', f'hydra.run.dir={attempt}/hydra']
    (attempt/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    # Online, as the README command runs: mistral_common lists the tokenizer repository even when every file is cached.
    # The cache already holds the three pinned revisions; HTTPS goes through the local Wi-Fi proxy when it is listening.
    env = dict(os.environ, HF_HOME=str(root/'hub-official-dixtral'), HF_HUB_DISABLE_TELEMETRY='1', MANIFEST_DIR=str(root/'data/manifests'),
               MUSAN_ROOT=str(root/'data'), EXPERIMENT_PATH=str(attempt), WANDB_MODE='disabled', HYDRA_FULL_ERROR='1',
               PYTHONPATH=f'{source}:{source}/src', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env.pop('HF_HUB_CACHE', None)
    env.pop('HF_HUB_OFFLINE', None)
    if subprocess.run(['bash', '-c', 'exec 3<>/dev/tcp/127.0.0.1/8899'], capture_output=True).returncode == 0:
        env.update(HTTPS_PROXY='http://127.0.0.1:8899', HTTP_PROXY='http://127.0.0.1:8899')
    with (attempt/'decode.log').open('x') as log:
        done = subprocess.run(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *command],
                              cwd=attempt, env=env, stdout=log, stderr=subprocess.STDOUT)
    text = (attempt/'decode.log').read_text(errors='replace')
    loads = re.findall(r'(_IncompatibleKeys\(.{0,400}|<All keys matched successfully>|✓ Loaded \d+ FDDT tensors[^\n]*)', text)
    row = dict(run=run, group=group, extra=args.extra, returncode=done.returncode, command=command, load_messages=[m[:400] for m in loads])
    if done.returncode == 0:
        official, = (attempt/'decode').rglob('all_session_wer.csv')

        def table(path):
            with path.open() as stream:
                return {r['session_id']: r for r in csv.DictReader(stream)}

        a = table(official)
        b, where = {}, {}
        for production in productions:
            stored, = (production/'decode').rglob('all_session_wer.csv')
            for session, values in table(stored).items():
                b[session], where[session] = values, stored.parent
        assert set(a) == set(b)
        keys = [k for k in next(iter(a.values())) if k.startswith(('tcp_', 'cp_')) and not k.endswith(('assignment', '_json'))]
        files = same = 0
        differing = set()
        for session in a:
            for name in ('tcp_wer_hyp.json', 'ref.json'):
                x, y = official.parent/'wer'/session/name, where[session]/'wer'/session/name
                if x.is_file() and y.is_file():
                    files += 1
                    if x.read_bytes() == y.read_bytes():
                        same += 1
                    else:
                        differing.add(session)
        row.update(recordings=len(a), sessions_with_different_error_counts=sorted(s for s in a if any(a[s][k] != b[s][k] for k in keys)),
                   byte_identical_hypothesis_and_reference_files=[same, files], sessions_with_different_files=sorted(differing),
                   cp_errors=dict(readme=sum(int(float(r['cp_errors'])) for r in a.values()), stored=sum(int(float(r['cp_errors'])) for r in b.values())),
                   cp_length=dict(readme=sum(int(float(r['cp_length'])) for r in a.values()), stored=sum(int(float(r['cp_length'])) for r in b.values())))
    rows.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != 'command'})[:1500], flush=True)
result = dict(source_commit=commit, source_tree_clean=True, python=str(python), hub_cache='.artifacts/hub-official-dixtral',
              base_model='mistralai/Voxtral-Mini-3B-2507@3060fe34b35ba5d44202ce9ff3c097642914f8f3',
              fddt_source='BUT-FIT/DiCoW_v3_3_large@e4198692189ff6058eaa1e7b63401911e0d78974',
              reinit_from='BUT-FIT/Dixtral_QA@83d1ee5649097e4b6c0bd711080aa0cabadd96db', rows=rows,
              tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(base/'evidence/inputs'/('dixtral-readme-command-check'+(f'-{args.tag}' if args.tag else '')+'.json')).write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
