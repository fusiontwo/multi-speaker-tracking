import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT.parent

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + '\n')

def provenance(config):
    files = sorted((ROOT / 'src').rglob('*.py'))
    return dict(config=config, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                python=sys.executable,
                git_head=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                note='Parent repository has pre-existing changes. Source hashes identify executed code.')
