"""Reuse the project's lossless bytecode archiver one environment at a time."""
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('.artifacts').resolve()
tool = root / 'tools/archive_bytecode.py'
template = tool.read_text()
out = root / 'staging/bytecode-20261205'
out.mkdir(exist_ok=True)
for env in sorted((root / 'env').iterdir()):
    if shutil.disk_usage(root).free >= 46_000_000_000:
        break
    if not env.is_dir() or env.is_symlink():
        continue
    dest = out / (env.name + '.tar.zst')
    if dest.exists():
        continue
    src = template.replace("root=Path(__file__).resolve().parents[1]", 'root=Path(' + repr(str(root)) + ')')
    src = src.replace("env=root/'env'", 'env=Path(' + repr(str(env)) + ')')
    src = src.replace("archive=root/'staging/env-bytecode-20261126T0316.tar.zst'", 'archive=Path(' + repr(str(dest)) + ')')
    subprocess.run([sys.executable, '-IB', '-c', src], check=True)
