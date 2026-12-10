"""Rebuild the Linux scorer from the runtime dependency graph in the dated pyannote.audio lock."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
revision = '365704d3364f2d71e9b1aced6cca4ddbea6d3e6c'
source = root / 'src/community-benchmark-20250814'
lock = (source / 'uv.lock').read_bytes()
assert lock == subprocess.check_output(['git','-C',source,'show',revision+':uv.lock'])
packages = {pkg['name']:pkg for pkg in tomllib.loads(lock.decode())['package']}
assert sys.version_info[:2] == (3,12) and sys.platform == 'linux'
tags = set(sys_tags())
selected = {}


def resolve(name):
    if name in selected:
        return
    pkg = packages[name]
    wheels = [w for w in pkg['wheels'] if tags.intersection(parse_wheel_filename(w['url'].rsplit('/',1)[1])[3])]
    wheel, = wheels
    assert wheel['hash'].startswith('sha256:') and wheel['url'].startswith('https://files.pythonhosted.org/')
    selected[name] = dict(version=pkg['version'],url=wheel['url'],sha256=wheel['hash'].split(':')[1])
    for dependency in pkg.get('dependencies',[]):
        assert set(dependency) == {'name'}, dependency
        resolve(dependency['name'])


resolve('pyannote-metrics')
# metrics.types imports Literal from this module. The release candidate omits it
# from its direct requirements, but the publisher's project lock pins the wheel.
resolve('typing-extensions')
uv = root / 'tools/bin/uv'
env = root / 'env/community-first-score-metrics'
python = env / 'bin/python'
if not python.exists():
    subprocess.run([uv,'venv','--python',sys.executable,env],check=True)
requirements = root/'logs/community-first-score-metrics.requirements'
requirements.write_text(''.join(f"{name} @ {p['url']} --hash=sha256:{p['sha256']}\n"
                                for name,p in sorted(selected.items())))
subprocess.run([uv,'pip','install','--no-cache','--no-deps','--require-hashes','--only-binary',':all:',
                '--python',python,'-r',requirements],check=True)
verify = ('import importlib.metadata as m,json; '
          'print(json.dumps({d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()}))')
installed = json.loads(subprocess.check_output([python,'-I','-c',verify]))
assert installed == {name:p['version'] for name,p in selected.items()}
receipt = dict(revision=revision,source='https://github.com/pyannote/pyannote-audio/blob/'+revision+'/uv.lock',
               lock_sha256=hashlib.sha256(lock).hexdigest(),packages=selected,executable=str(python),
               requirements_sha256=hashlib.sha256(requirements.read_bytes()).hexdigest())
(base/'evidence/inputs/community-first-score-metrics-lock.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(len(selected),python)
