"""Check the card's raw-annotation NOTSOFAR-1 figures (s80 20.480, v2 19.314): score the stored RTTMs against the raw official
annotations (data/diarization-benchmarks/nsf/rttm) with the release dscore, as recipes/ami.py does.
Usage: <python with numpy/scipy> -I phase2_nsf_raw_check.py <artifacts> <out.json>"""
import json, os, subprocess, sys
from pathlib import Path
root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
DS = root / 'src/diarizen/dscore'
ref = root / 'data/diarization-benchmarks/nsf/rttm'
res = {}
for name in ('diarizen-nsf', 'diarizen-v2-nsf', 'diarizen-b32-nsf', 'diarizen-v2-b32-nsf'):
    folder = root / 'outputs' / name
    cmd = [sys.executable, str(DS / 'score.py'), '-r', str(ref), '-s', *map(str, sorted(folder.glob('*.rttm'))), '--collar', '0', '--n_digits', '15']
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=DS, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1'))
    res[name] = float(next(l for l in done.stdout.splitlines() if l.startswith('*** OVERALL')).split()[3])
    print(name, res[name], flush=True)
out.write_text(json.dumps(dict(reference=str(ref), der=res), indent=1))
