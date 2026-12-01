"""Prepare the reviewer's own re-run of the UNMODIFIED first release abb1e53 (git archive, no edits).

Writes, under <scratch>/unmod/<split>/: evaluation.yaml (released AMI infer YAML with only the five path/worker keys
changed), an empty training Kaldi dir, an empty test folder (weights come from init_ckpt), and verifies the
exported tree equals the commit's blobs. The val dir is the reviewer's regenerated 8 kHz Kaldi dir from
recompute_der.py.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import hyperpyyaml
import yaml

ROOT = Path('/home/yereum/speech-official-XyMSS1')
REPO = ROOT / 'src/lseend'
COMMIT = 'abb1e530f43ab34749455dfc98c0a4694f508095'
scratch = Path(sys.argv[1])
out = Path(sys.argv[2])
tree = scratch / 'tree_abb1e53'
if not tree.exists():
    tree.mkdir(parents=True)
    archive = subprocess.run(['git', '-C', str(REPO), 'archive', COMMIT, 'LS-EEND'], check=True, capture_output=True).stdout
    subprocess.run(['tar', '-x', '-C', str(tree)], input=archive, check=True)
listing = subprocess.run(['git', '-C', str(REPO), 'ls-tree', '-r', COMMIT, 'LS-EEND'], check=True, capture_output=True,
                         text=True).stdout.splitlines()
diff, n = [], 0
for line in listing:
    meta, path = line.split('\t')
    blob = meta.split()[2]
    data = subprocess.run(['git', '-C', str(REPO), 'cat-file', 'blob', blob], check=True, capture_output=True).stdout
    n += 1
    if (tree / path).read_bytes() != data:
        diff.append(path)
on_disk = sorted(str(p.relative_to(tree)) for p in (tree / 'LS-EEND').rglob('*') if p.is_file())
tracked = sorted(line.split('\t')[1] for line in listing)
ckpt = ROOT / 'models/lseend/ami.ckpt'
ck_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
info = dict(commit=COMMIT, tracked_files=n, files_different=diff, extra_files=sorted(set(on_disk) - set(tracked)),
            checkpoint_sha256=ck_sha)
for split in ('test', 'dev'):
    run = scratch / 'unmod' / split
    run.mkdir(parents=True, exist_ok=False)
    (run / 'empty-train').mkdir()
    for name in ('wav.scp', 'utt2spk', 'segments', 'reco2dur'):
        (run / 'empty-train' / name).write_text('')
    (run / 'folder-without-ckpt').mkdir()
    conf = tree / 'LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    cfg = hyperpyyaml.load_hyperpyyaml(conf.read_text())
    cfg['data'].update(train_data_dir=str(run / 'empty-train'), val_data_dir=str(scratch / 'work' / split))
    cfg['training'].update(n_workers=0, init_ckpt=str(ckpt))
    cfg['log']['log_dir'] = str(run / 'logs/model')
    (run / 'evaluation.yaml').write_text(yaml.safe_dump(cfg))
    info[split] = dict(run=str(run), yaml_sha256_released=hashlib.sha256(conf.read_bytes()).hexdigest())
(out / 'unmodified_rerun_prepare.json').write_text(json.dumps(info, indent=1) + '\n')
print(json.dumps(info, indent=1))
