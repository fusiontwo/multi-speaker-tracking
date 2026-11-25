"""Compare author-distributed MSDWild few.val annotations in all three layouts."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


base = Path(__file__).resolve().parents[1]
docs = base / '.artifacts/docs'
lock = json.loads((base / 'locks/msdwild-official.json').read_text())


def published(filename, url):
    cache = docs / filename
    if not cache.exists():
        with urlopen(Request(url, headers={'User-Agent': 'speech-baseline-verification'}), timeout=45) as response:
            data = response.read()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return cache.read_bytes()


tree_url = f"https://api.github.com/repos/{lock['repo']}/git/trees/{lock['revision']}?recursive=1"
tree = json.loads(published('msdwild-revision.json', tree_url))
assert tree['sha'] == lock['revision']
blobs = {entry['path']: entry['sha'] for entry in tree['tree']}


def blob_id(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def read_rttm(filename, treepath):
    data = published(filename, f"https://raw.githubusercontent.com/{lock['repo']}/{lock['revision']}/{treepath}")
    assert blob_id(data) == blobs[treepath]
    groups = defaultdict(list)
    for line in data.splitlines(keepends=True):
        groups[line.split()[1].decode()].append(line)
    return groups, hashlib.sha256(data).hexdigest()


few, few_sha = read_rttm('few.val.rttm', 'rttms/few.val.rttm')
all_turns, all_sha = read_rttm('msdwild-all.rttm', 'rttms/all.rttm')
assert len(few) == 490 and set(few) == set(lock['files'])
assert few_sha == lock['references']['few.val']
rows = []
for uid, turns in sorted(few.items()):
    data = b''.join(turns)
    original_path = f'visualization/rttm_per_file/{uid}.rttm'
    assert turns == all_turns[uid] and blob_id(data) == blobs[original_path], uid
    rows.append(dict(uid=uid, turns=len(turns), per_file_blob=blobs[original_path],
                     sha256=hashlib.sha256(data).hexdigest()))
result = dict(revision=tree['sha'], few_val_sha256=few_sha, all_sha256=all_sha,
              byte_identical_files=len(rows), reference_turns=sum(r['turns'] for r in rows), rows=rows)
(base / 'evidence/inputs/msdwild-reference-releases.json').write_text(json.dumps(result, indent=2) + '\n')
print(result['byte_identical_files'], result['reference_turns'])
