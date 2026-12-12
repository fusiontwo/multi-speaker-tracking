"""Recover the serving implementation used in the published MOSS CI experiment."""
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
record = json.loads((base / 'evidence/inputs/moss-serving-comparison.json').read_bytes())
revision = record['tested_head']
repo = 'sgl-project/sglang-omni'
manifest = root / 'docs/sglang-moss-ci/sgl-project-sglang-omni-paths.json'
tree_url = f'https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1'
if not manifest.exists():
    with urlopen(tree_url, timeout=60) as response:
        manifest.parent.mkdir(exist_ok=True, parents=True)
        manifest.write_bytes(response.read())
tree = json.loads(manifest.read_bytes())
assert tree['sha'] == revision and not tree['truncated']
files = {r['path']: r for r in tree['tree'] if r['type'] == 'blob' and (
    r['path'].startswith('sglang_omni/') or r['path'] in
    ('pyproject.toml', 'docs/get_started/installation.md', 'docs/cookbook/moss_transcribe_diarize.md'))}
dest = root / 'src' / ('sglang-omni-' + revision[:12])


def verify(name, data):
    row = files[name]
    assert len(data) == row['size']
    header = f'blob {len(data)}\0'.encode()
    assert hashlib.sha1(header + data).hexdigest() == row['sha'], name


missing = set()
for name in files:
    path = dest / name
    if path.exists():
        verify(name, path.read_bytes())
    else:
        missing.add(name)
if missing:
    archive_url = f'https://codeload.github.com/{repo}/tar.gz/{revision}'
    with urlopen(archive_url, timeout=90) as response, tarfile.open(fileobj=response, mode='r|gz') as archive:
        for entry in archive:
            prefix, _, name = entry.name.partition('/')
            if name not in missing:
                continue
            assert prefix == 'sglang-omni-' + revision and entry.isfile()
            data = archive.extractfile(entry).read()
            verify(name, data)
            path = dest / name
            path.parent.mkdir(exist_ok=True, parents=True)
            pending = path.with_suffix(path.suffix + '.pending')
            pending.write_bytes(data)
            pending.replace(path)
            missing.remove(name)
            if not missing:
                break
assert not missing
hashes = {name: hashlib.sha256((dest / name).read_bytes()).hexdigest() for name in sorted(files)}
output = dict(repository=repo, revision=revision, tree_url=tree_url, files=len(files),
              manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
              package_manifest_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
              implementation={k: v for k, v in hashes.items() if '/moss_transcribe_diarize/' in k or '/' not in k})
(base / 'evidence/inputs/moss-serving-ci-sources.json').write_text(json.dumps(output, indent=2) + '\n')
print(dest, len(files), output['package_manifest_sha256'])
