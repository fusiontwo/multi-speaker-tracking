"""Local paths and deterministic evidence I/O."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ART = BASE / '.artifacts'
SOURCE = ART / 'src/dixtral'
OUT = ART / 'outputs'
MAN = ART / 'data/manifests'
EVIDENCE = BASE / 'evidence/inputs'
QA_CUTS, = (MAN / 'notsofar1').glob('*_qa.jsonl.gz')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rel(path):
    return str(path.relative_to(BASE))


def jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
        return [json.loads(line) for line in f]


def write(name, obj):
    path = HERE / name
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        if path.suffix == '.jsonl':
            for row in obj:
                print(json.dumps(row, sort_keys=True, ensure_ascii=False), file=f)
        else:
            print(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2), file=f)
    temp.replace(path)
