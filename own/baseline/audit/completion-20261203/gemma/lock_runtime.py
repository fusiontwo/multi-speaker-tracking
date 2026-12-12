"""Bind the effective package search path of the real E4B pilot and the separate attention check."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / '.artifacts'


def inventory(side):
    if side == 'pilot':
        sys.path.insert(0, str(ART / 'env/gemma-e4b-vision-overlay'))
    packages = {}
    for dist in md.distributions():
        name = re.sub(r'[-_.]+', '-', dist.metadata['Name']).lower()
        if name in packages:
            continue
        record = dist.read_text('RECORD')
        packages[name] = dict(version=dist.version, record_sha256=(
            hashlib.sha256(record.encode()).hexdigest() if record is not None else None))
    import torch
    expected = {'torch':'2.8.0', 'transformers':'4.55.0', 'timm':'1.0.19', 'torchvision':'0.23.0'}
    build = '2.8.0+cu128' if side == 'pilot' else '2.12.0+cu132'
    assert torch.__version__ == build
    if side == 'attention_comparison':
        expected = {'torch':'2.12.0+cu132', 'transformers':'5.18.0'}
    for key, value in expected.items():
        assert packages[key]['version'] == value, (key, packages[key]['version'], value)
    return dict(python=platform.python_version(), machine=platform.machine(), torch_build=build, packages=packages)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        print(json.dumps(inventory(sys.argv[1]), sort_keys=True))
    else:
        envs = {'pilot':'dixtral-gpu', 'attention_comparison':'nemotron-official-cu13'}
        locked = {}
        for side, env in envs.items():
            interpreter = ART / 'env' / env / 'bin/python'
            data = subprocess.check_output([str(interpreter), '-IB', __file__, side])
            locked[side] = dict(interpreter=str(interpreter.relative_to(ROOT)), **json.loads(data))
        locked['same_physical_host'] = True
        locked['pilot_overlay'] = '.artifacts/env/gemma-e4b-vision-overlay'
        files = [HERE / 'kv/sharing.py', HERE / 'kv/whole.py', HERE / 'kv/train.py', HERE / 'g3_eval.py',
                 HERE / 'pllm_gemma3n_licensed.py', HERE / 'kv/upstream.py',
                 *sorted((HERE / 'kv/pilot-code').glob('*.py'))]
        locked['local_source_sha256'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        pending = HERE / 'runtime-lock.pending'
        pending.write_text(json.dumps(locked, indent=2) + '\n')
        pending.replace(HERE / 'runtime-lock.json')
