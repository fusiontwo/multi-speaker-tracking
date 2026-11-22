"""Commit an exact local source snapshot without modifying the parent Git repository.

Run after all source/configuration/documentation edits, before provenance capture.
No data, model weights, credentials, dependency directories or result arrays are added.
The file set is exactly the explicit source manifest used by scripts.provenance.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess

from scripts.provenance import ROOT, sha, source_hashes


def main():
    files = source_hashes()
    now = datetime.now(timezone.utc)
    repo = ROOT / 'results/logs/source_snapshots' / now.strftime('%Y%m%dT%H%M%S.%fZ')
    repo.mkdir(parents=True, exist_ok=False)
    record=ROOT/'results/logs/own_source_snapshot.json'
    previous=json.loads(record.read_text()) if record.exists() else {}
    old=ROOT/previous.get('repository','.')
    reuse=old.parent==repo.parent and (old/'.git').is_dir()
    if reuse:
        # Local clones share immutable object bytes while retaining a standalone object store.
        subprocess.run(['git','clone','--quiet','--local','--no-checkout',str(old),str(repo)],check=True)
    for relative, expected in files.items():
        content = (ROOT / relative).read_bytes()
        assert hashlib.sha256(content).hexdigest() == expected
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        archived=old/relative
        if reuse and archived.is_file() and not archived.is_symlink() and sha(archived)==expected:
            os.link(archived,target)
        else:
            target.write_bytes(content)
    manifest = repo / 'SOURCE_MANIFEST.json'
    manifest.write_text(json.dumps(dict(source_hashes=files), indent=2) + '\n')

    def git(*args):
        return subprocess.run(['git', '-C', str(repo), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    if reuse:git('remote','remove','origin')
    else:git('init', '--quiet')
    git('add', '--all')
    git('-c', 'user.name=Baseline Reproduction Automation',
        '-c', 'user.email=reproduction@localhost', '-c', 'commit.gpgsign=false',
        '-c', 'core.hooksPath=/dev/null',
        'commit', '--allow-empty', '--quiet', '-m', 'Capture verified baseline source and configuration snapshot')
    commit = git('rev-parse', 'HEAD')
    assert git('status', '--porcelain') == ''
    assert len(git('ls-files').splitlines()) == len(files) + 1
    # Verify committed bytes, not just the working files copied above.
    for relative, expected in files.items():
        content = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{relative}'],
                                 check=True, capture_output=True).stdout
        assert hashlib.sha256(content).hexdigest() == expected
    assert source_hashes() == files, 'Live source changed while snapshot was created.'
    evidence = dict(created_utc=now.isoformat(), repository=str(repo.relative_to(ROOT)),
                    commit=commit, manifest=str(manifest.relative_to(ROOT)),
                    manifest_sha256=sha(manifest), source_files=len(files),
                    committed_blob_hashes_verified=True, parent_repository_modified=False,
                    scope='Local source/configuration/documentation snapshot; dependencies, raw data, checkpoints and results remain separately recorded.')
    (ROOT / 'results/logs/own_source_snapshot.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
