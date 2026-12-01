"""Check that every cpython-312 .pyc under the official tree was compiled from the current source (header + code equality)."""
import sys
sys.dont_write_bytecode = True
import json, marshal, os, struct
from pathlib import Path
SRC = Path('/home/yereum/speech-official-XyMSS1/src/dixtral')
tag = sys.implementation.cache_tag
rows = []
for pyc in sorted(SRC.rglob(f'__pycache__/*.{tag}.pyc')):
    src = pyc.parent.parent/(pyc.name.split('.')[0]+'.py')
    data = pyc.read_bytes()
    flags = struct.unpack('<I', data[4:8])[0]
    mtime, size = struct.unpack('<II', data[8:16])
    st = src.stat() if src.exists() else None
    header_ok = st is not None and flags == 0 and mtime == int(st.st_mtime) & 0xFFFFFFFF and size == st.st_size & 0xFFFFFFFF
    code = marshal.loads(data[16:])
    fresh = compile(src.read_bytes(), code.co_filename, 'exec', dont_inherit=True) if st else None
    rows.append(dict(pyc=str(pyc.relative_to(SRC)), header_matches_source=header_ok, code_equal=fresh == code))
out = dict(cache_tag=tag, n=len(rows), header_ok=sum(r['header_matches_source'] for r in rows), code_equal=sum(r['code_equal'] for r in rows),
           bad=[r for r in rows if not (r['header_matches_source'] and r['code_equal'])])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
print({k: v for k, v in out.items() if k != 'bad'}, out['bad'][:5])
