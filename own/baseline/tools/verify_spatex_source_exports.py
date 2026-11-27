"""Check which original scene exports from the publisher's SHA-256 list occur in Git."""
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path


base = Path(__file__).resolve().parents[1]
repo = (base / '.artifacts/src/spatex').resolve()
release = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'


def git(*args):
    return subprocess.check_output(['git', '-C', repo, *args])


def main():
    assert git('rev-parse', '--is-shallow-repository').strip() == b'false'
    revisions = git('rev-list', 'HEAD').decode().splitlines()
    assert release in revisions
    paths_by_blob = {}
    for revision in revisions:
        for item in git('ls-tree', '-rz', revision).split(b'\0'):
            if not item:
                continue
            meta, path = item.decode().split('\t', 1)
            if path.lower().endswith('.csv'):
                _, kind, blob = meta.split()
                assert kind == 'blob'
                paths_by_blob.setdefault(blob, set()).add(path)
    paths_by_sha = {}
    for blob, paths in paths_by_blob.items():
        digest = hashlib.sha256(git('cat-file', 'blob', blob)).hexdigest()
        paths_by_sha.setdefault(digest, set()).update(paths)

    manifest = git('show', f'{release}:results/SOURCES.json')
    tables = []
    for entry in json.loads(manifest):
        path = entry['public_file']
        if not path.startswith('results/per_scene/pact_full/'):
            continue
        public = git('show', f'{release}:{path}')
        digest = hashlib.sha256(public).hexdigest()
        assert path in paths_by_sha[digest]
        table = csv.DictReader(io.StringIO(public.decode()))
        ids = [r['sample_id'] for r in table]
        assert len(ids) == len(set(ids)) == 500
        tables.append(dict(public_table=path, public_sha256=digest, columns=table.fieldnames,
                           scene_count=len(ids), source=entry['source'], source_sha256=entry['source_sha256'],
                           matching_source_csv_paths=sorted(paths_by_sha.get(entry['source_sha256'], ()))))
    assert len(tables) == 3
    report = dict(official_repository=git('remote', 'get-url', 'origin').decode().strip(),
                  commits_examined=revisions, manifest_revision=release,
                  manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                  distinct_git_csv_blobs=len(paths_by_blob), tables=tables)
    output = base / 'evidence/inputs/spatex-source-export-hashes.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    for r in tables:
        print(r['public_table'], r['scene_count'], r['matching_source_csv_paths'])


if __name__ == '__main__':
    main()
