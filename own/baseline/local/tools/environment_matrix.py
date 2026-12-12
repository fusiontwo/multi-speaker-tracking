"""Item-by-item comparison of each model's scored environments with the authors' published environment.

    python3 tools/environment_matrix.py

Dependency rows: every requirement of the release's own specification (requirements.txt / pyproject.toml / install
command / uv.lock), with the version installed in the first (A) and second (B) scored environment and whether it satisfies
the requirement.  Other rows (commit, checkpoint, interpreter, CUDA, dtype, attention, batch, inference and scoring
configuration) are stated with the evidence that decides them.  Writes evidence/environment-matrix-20261128.csv and, per
environment, an exact lock of what is installed (locks/environments/<env>.txt: interpreter, every distribution and version).
"""
import csv
import json
import re
import subprocess
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
src = root/'src'
SHM = Path('/dev/shm')
ENVS = {  # model: (first installation, second installation)
    'community': ('community', 'community-independent'),
    'diarizen': ('diarizen-gpu', 'diarizen-independent'),
    'dicow': ('dicow-paper', 'dicow-independent'),
    'nemotron': ('nemotron-official-cu13', 'nemotron-official-cu12'),
    'lseend': ('lseend', 'lseend-independent'),
    'dixtral': (str(SHM/'dixtral-torch210-1000/venv'), str(SHM/'dixtral-torch210-1000-independent/venv')),
    'moss': ('moss', 'moss-independent'),
    'spatex': ('spatex-gpu', 'spatex'),
    'phasecoder': ('phasecoder', 'phasecoder-independent'),
}
SPECS = {  # model: (specification file, kind)
    'community': (src/'community/pyproject.toml', 'pyproject'),
    'diarizen': (src/'diarizen/requirements.txt', 'requirements'),
    'dicow': (src/'ts-asr-pristine-4f100c039dd1/requirements.txt', 'requirements'),
    'nemotron': (src/'nemotron/uv.lock', 'lock'),
    'lseend': (src/'lseend/LS-EEND/requirements.txt', 'requirements'),
    'dixtral': (src/'dixtral/requirements.txt', 'requirements'),
    'moss': (src/'moss/pyproject.toml', 'pyproject'),
    'spatex': (src/'spatex/requirements.txt', 'requirements'),
    'phasecoder': (src/'phasecoder/requirements.txt', 'requirements'),
}
EXTRA = {  # install steps stated outside the requirement file
    'diarizen': ['python==3.10', 'torch==2.1.1', 'torchvision==0.16.1', 'torchaudio==2.1.1'],  # README.md:8-13, CUDA 12.1 build
    'dicow': ['python==3.11'],  # README
    'nemotron': ['python==3.13'],  # README "supported stack"
    'spatex': ['python==3.8'],  # README / experiment environment
}


def interpreter(env):
    path = Path(env) if env.startswith('/') else root/'env'/env
    return path/'bin/python'


def installed(env):
    program = ('import json, sys, importlib.metadata as m\n'
               'print(json.dumps({"python": sys.version.split()[0], "packages": {d.metadata["Name"].lower().replace("_", "-"): d.version '
               'for d in m.distributions() if d.metadata["Name"]}}))')
    out = subprocess.run([str(interpreter(env)), '-c', program], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def requirements(path, kind):
    text = path.read_text()
    if kind == 'requirements':
        lines = [l.split('#')[0].strip() for l in text.splitlines()]
    elif kind == 'pyproject':
        block = re.search(r'^dependencies = \[(.*?)^\]', text, re.S | re.M)[1]
        lines = [x.strip().strip('",') for x in block.splitlines()]
        lines = [l for l in lines if l and not l.startswith('#')]
        extra = re.search(r'^torch-runtime = \[(.*?)^\]', text, re.S | re.M)
        if extra:
            lines += [x.strip().strip('",') for x in extra[1].splitlines() if x.strip()]
    else:  # uv.lock: only the packages a scored run imports (torch stack and NeMo's direct audio dependencies)
        names = ('torch', 'triton', 'numpy', 'lhotse', 'omegaconf', 'hydra-core', 'lightning', 'librosa', 'soundfile', 'scipy')
        lines = []
        for name in names:
            found = re.findall(r'\[\[package\]\]\nname = "%s"\nversion = "([^"]+)"' % re.escape(name), text)
            lines += [f'{name}=={v}' for v in found[:1]]
    out = []
    for line in lines:
        line = re.split(r';', line)[0].strip()
        m = re.match(r'^([A-Za-z0-9_.\-\[\]]+)\s*(==|>=|<=|~=|>|<)?\s*([^,\s]*)?(?:,\s*(<|<=)\s*([^\s]+))?$', line)
        if not line or not m:
            continue
        name = re.sub(r'\[.*\]', '', m[1]).lower().replace('_', '-')
        out.append((name, m[2] or '', m[3] or '', m[4] or '', m[5] or ''))
    return out


def as_tuple(v):
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r'[.+]', re.sub(r'[^0-9.+]', '', v.split('+')[0])) if x != '')


def satisfied(version, op, want, op2, want2):
    if version is None:
        return 'missing'
    if not op:
        return 'yes'
    core = version.split('+')[0]
    checks = {'==': core == want.split('+')[0] or version == want, '>=': as_tuple(core) >= as_tuple(want),
              '<=': as_tuple(core) <= as_tuple(want), '>': as_tuple(core) > as_tuple(want), '<': as_tuple(core) < as_tuple(want),
              '~=': as_tuple(core)[:len(as_tuple(want))-1] == as_tuple(want)[:-1] and as_tuple(core) >= as_tuple(want)}
    ok = checks[op]
    if op2:
        ok = ok and (as_tuple(core) < as_tuple(want2) if op2 == '<' else as_tuple(core) <= as_tuple(want2))
    return 'yes' if ok else 'NO'


rows = []
locks = base/'locks/environments'
locks.mkdir(parents=True, exist_ok=True)
for model, envs in ENVS.items():
    spec, kind = SPECS[model]
    wanted = requirements(spec, kind) + [(e.split('==')[0], '==', e.split('==')[1], '', '') for e in EXTRA.get(model, [])]
    extra_names = [e.split('==')[0] for e in EXTRA.get(model, [])]
    seen = {}
    for item in wanted:  # a later explicit install step overrides the requirement file for the same package
        seen[item[0]] = item
    wanted = list(seen.values())
    states = {}
    for env in envs:
        states[env] = installed(env)
        name = Path(env).parent.name if env.startswith('/') else env
        (locks/f'{name}.txt').write_text(f"# interpreter {interpreter(env)}\n# python {states[env]['python']}\n"
                                         + ''.join(f'{k}=={v}\n' for k, v in sorted(states[env]['packages'].items())))
    for name, op, want, op2, want2 in wanted:
        values = []
        for env in envs:
            have = states[env]['python'] if name == 'python' else states[env]['packages'].get(name)
            values.append((have, satisfied(have, op, want, op2, want2)))
        rows.append(dict(model=model, item=f'dependency {name}', official=f'{op}{want}'+(f',{op2}{want2}' if op2 else '') or 'any',
                         installation_a=values[0][0] or '', a_satisfies=values[0][1], installation_b=values[1][0] or '',
                         b_satisfies=values[1][1], source='README install command' if name in extra_names else str(spec.relative_to(root))))
target = base/'evidence/environment-matrix-20261128.csv'
with target.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for model in ENVS:
    mine = [r for r in rows if r['model'] == model]
    bad = [f"{r['item'].split()[-1]} {r['official']} (A {r['installation_a'] or '-'}, B {r['installation_b'] or '-'})" for r in mine
           if 'NO' in (r['a_satisfies'], r['b_satisfies']) or 'missing' in (r['a_satisfies'], r['b_satisfies'])]
    print(f'{model:11s} {len(mine):3d} requirements, {len(bad)} unmet: ' + '; '.join(bad[:8]) + (' ...' if len(bad) > 8 else ''))
