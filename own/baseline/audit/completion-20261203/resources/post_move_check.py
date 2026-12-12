"""Check all strict evidence bindings at their original caller paths after relocation."""
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
audit=HERE.parent/'acceptance'
spec=importlib.util.spec_from_file_location('frozen_bindings',audit/'pass_bindings.py')
verify=importlib.util.module_from_spec(spec);spec.loader.exec_module(verify)
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before=audit/'pass-bindings.json'
expected=json.loads(before.read_bytes())
with TemporaryDirectory() as tmp:
    verify.HERE=Path(tmp)
    verify.main()
    now=json.loads((verify.HERE/'pass-bindings.json').read_bytes())
assert datetime.fromisoformat(now['at'])>datetime.fromisoformat(expected['at'])
assert {k:v for k,v in now.items() if k!='at'}=={k:v for k,v in expected.items() if k!='at'}
assert len(now['conditions'])==35
result=dict(at=datetime.now().astimezone().isoformat(),conditions=35,match_except_verification_timestamp=True,
            original_manifest_sha256=digest(before),transfers={p.name:digest(p) for p in [HERE/'public-weight-transfer.json',HERE/'rsl-archive-transfer.json']})
path=HERE/'strict-bindings-after-transfer.json'
if not path.exists():
    with path.with_suffix('.pending').open('x') as f:
        json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    path.with_suffix('.pending').replace(path)
