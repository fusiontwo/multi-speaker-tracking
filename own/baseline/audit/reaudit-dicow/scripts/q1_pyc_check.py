"""Re-audit: every cpython-311 .pyc in the two exported official trees is the compilation of its (commit-equal) source, so no stale or
planted bytecode can have run instead of the source (the tree checks exempt __pycache__). Run with the official env's Python 3.11:
    .artifacts/env/dicow-official-torch270/bin/python -I audit/reaudit-dicow/scripts/q1_pyc_check.py
Header (flags, source mtime, size) and the code object (byte-equal marshal, else code-object equality) are compared with a fresh compile of the source; read-only."""
import importlib.util, json, marshal, struct, sys
from pathlib import Path
root = Path('/home/yereum/speech-official-XyMSS1/src')
res = {}
for tree in ('ts-asr-pristine-4f100c039dd1', 'ts-asr-pristine-4f100c039dd1-b'):
    ok, bad, orphan = 0, [], []
    tag = sys.implementation.cache_tag
    for pyc in sorted((root/tree).rglob(f'*.{tag}.pyc')):
        src = pyc.parent.parent/(pyc.name.split('.')[0] + '.py')
        if not src.is_file():
            orphan.append(str(pyc)); continue
        data = pyc.read_bytes()
        magic, flags, mtime, size = data[:4], struct.unpack('<I', data[4:8])[0], *struct.unpack('<II', data[8:16])
        st = src.stat()
        code = compile(src.read_bytes(), str(src), 'exec', dont_inherit=True)
        same = (magic == importlib.util.MAGIC_NUMBER and flags == 0 and mtime == int(st.st_mtime) & 0xFFFFFFFF
                and size == st.st_size & 0xFFFFFFFF and (data[16:] == marshal.dumps(code) or marshal.loads(data[16:]) == code))
        # marshal output can differ only in reference flags (FLAG_REF depends on refcounts at dump time); code objects compare
        # bytecode, constants, names, line tables and nested code objects
        ok += same
        if not same:
            bad.append(str(pyc.relative_to(root)))
    res[tree] = dict(cache_tag=tag, matching=ok, not_matching=bad, orphan=orphan)
out = Path('/home/yereum/proj/multi-speaker/own/baseline/audit/reaudit-dicow/out/q1_pyc_check.json')
out.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res, indent=1))
