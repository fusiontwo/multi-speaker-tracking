"""Check 1a/1b: pristine export == commit 7db2e47c blobs; checkpoint copy == released checkpoint + _METADATA only.
Read-only. Writes out/c1_export_checkpoint.json."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
ART = (PKG / '.artifacts').resolve()
REPO = ART / 'src/phasecoder'
PRISTINE = ART / 'src/phasecoder-pristine-7db2e47c'
CKPT = ART / 'outputs/phasecoder-trackb-20261130/checkpoint-v1-with-metadata'
COMMIT = '7db2e47c4653041d5a526236f6f61e44debf3efa'
OUTF = PKG / 'audit/phasecoder-research-review-20261130/out/c1_export_checkpoint.json'


def blob_sha1(p):
    d = p.read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


ls = subprocess.run(['git', '--no-optional-locks', '-C', str(REPO), 'ls-tree', '-r', COMMIT], check=True,
                    capture_output=True, text=True).stdout.splitlines()
head = subprocess.run(['git', '--no-optional-locks', '-C', str(REPO), 'rev-parse', COMMIT + '^{commit}'], check=True,
                      capture_output=True, text=True).stdout.strip()
rows, mism = [], []
commit_paths = set()
for line in ls:
    meta, path = line.split('\t', 1)
    mode, kind, blob = meta.split()
    commit_paths.add(path)
    lp = PRISTINE / path
    got = blob_sha1(lp) if lp.is_file() else None
    if got != blob:
        mism.append(path)
    rows.append((path, blob, got))
exported = {str(p.relative_to(PRISTINE)) for p in PRISTINE.rglob('*') if p.is_file()}
extra = sorted(exported - commit_paths)
missing = sorted(commit_paths - exported)

# checkpoint copy vs released files in the pristine export
rel = PRISTINE / 'checkpoints/v1'
rel_files = {str(p.relative_to(rel)): sha256(p) for p in rel.rglob('*') if p.is_file()}
cp_files = {str(p.relative_to(CKPT)): sha256(p) for p in CKPT.rglob('*') if p.is_file()}
only_in_copy = sorted(set(cp_files) - set(rel_files))
only_in_release = sorted(set(rel_files) - set(cp_files))
differ = sorted(k for k in set(rel_files) & set(cp_files) if rel_files[k] != cp_files[k])
key = {k: sha256(PRISTINE / k) for k in ('phasecoder_jax/phasecoder_model.py', 'phasecoder_jax/checkpoint_utils.py',
                                          'phasecoder_jax/utils.py', 'phasecoder_jax/model_hparams.py')}
doc = dict(commit_resolved=head, commit_blobs=len(rows), exported_files=len(exported), mismatched_blobs=mism,
           extra_files_in_export=extra, missing_from_export=missing,
           export_equals_commit=(not mism and not extra and not missing),
           checkpoint_copy=dict(release_files=len(rel_files), copy_files=len(cp_files), only_in_copy=only_in_copy,
                                only_in_release=only_in_release, differing=differ,
                                metadata_sha256=cp_files.get('_METADATA'),
                                equals_release_plus_metadata=(only_in_copy == ['_METADATA'] and not only_in_release and not differ)),
           key_file_sha256=key)
OUTF.write_text(json.dumps(doc, indent=1) + '\n')
print(json.dumps({k: v for k, v in doc.items()}, indent=1))
