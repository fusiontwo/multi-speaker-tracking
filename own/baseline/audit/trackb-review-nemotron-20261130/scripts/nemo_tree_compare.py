"""Compare every file of an installed site-packages/nemo against `git show <commit>:nemo/<path>` (read-only)."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
repo = Path('/home/yereum/speech-official-XyMSS1/src/nemotron')
commit = '9b3fd8024303b2605990f4d07b86a43c204e32bb'
# blob ids of the commit tree under nemo/
out = subprocess.run(['git', '-C', str(repo), 'ls-tree', '-r', commit, 'nemo/'], capture_output=True, text=True, check=True).stdout
tree = {}
for line in out.splitlines():
    meta, path = line.split('\t', 1)
    tree[path] = meta.split()[2]
def blob(p):
    data = p.read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
report = {}
for env in sys.argv[1:]:
    site = Path(env) / 'lib/python3.13/site-packages'
    inst = {}
    for p in (site / 'nemo').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            inst['nemo/' + str(p.relative_to(site / 'nemo'))] = blob(p)
    missing = sorted(set(tree) - set(inst))
    extra = sorted(set(inst) - set(tree))
    differ = sorted(k for k in set(tree) & set(inst) if tree[k] != inst[k])
    report[env] = dict(files_in_commit=len(tree), files_installed=len(inst), equal=len(set(tree) & set(inst)) - len(differ),
                       differ=differ, missing_from_install=missing[:50], n_missing=len(missing), extra_in_install=extra[:50], n_extra=len(extra))
# example script + key files in the checkout itself vs commit
key = ['examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py']
chk = {}
for k in key:
    b = subprocess.run(['git', '-C', str(repo), 'rev-parse', f'{commit}:{k}'], capture_output=True, text=True, check=True).stdout.strip()
    chk[k] = dict(commit_blob=b, worktree_blob=blob(repo / k), equal=b == blob(repo / k))
report['checkout_example_script'] = chk
print(json.dumps(report, indent=1))
