#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/phasecoder/replay
before=0
[[ ! -f "$r/trajectory.jsonl" ]] || before=$(wc -l < "$r/trajectory.jsonl")
if bash "$r/dispatch.sh"; then status=0; else status=$?; fi
python3 - "$r" "$before" "$status" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);before,code=map(int,sys.argv[2:])
terminal=root/'complete.json';path=root/'trajectory.jsonl'
rows=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
if code==0 and terminal.is_file():
    outcome=dict(status='complete',evidence=str(terminal),sha256=hashlib.sha256(terminal.read_bytes()).hexdigest())
elif any(r.get('differences') for r in rows[before:]):
    outcome=dict(status='historical trajectory diverged',first_new_mismatch=next(r for r in rows[before:] if r.get('differences')),evidence=str(path))
else:raise SystemExit(code or 'Missing trajectory outcome')
tmp=root/'trajectory-outcome.pending'
tmp.write_text(json.dumps(outcome,indent=2)+'\n');tmp.replace(root/'trajectory-outcome.json')
PY
