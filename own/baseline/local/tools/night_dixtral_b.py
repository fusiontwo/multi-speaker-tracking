"""Start the independent Dixtral Table 3 run of a dataset only after the first environment is inside the tolerance.

    python -u tools/night_dixtral_b.py ami-sdm nsf lsmix-2 lsmix-3
"""
import json
import subprocess
import sys
import time

from dixtral_asr_runs import base, datasets, read_full

protocol = json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())['table_3']
for key in sys.argv[1:]:
    target = protocol[datasets[key]]['cpWER_percent']
    while (first := read_full(key, pinned=True)) is None:
        time.sleep(30)
    value = first['cpWER_percent']
    if abs(value - target) > 0.10:
        print(key, 'first environment', value, 'published', target, 'outside tolerance: independent run not started', flush=True)
        continue
    print(key, 'first environment', value, 'published', target, 'inside tolerance: starting the independent run', flush=True)
    subprocess.run([sys.executable, '-u', str(base/'tools/run_dixtral_asr.py'), '--pinned-runtime', '--independent', key], check=True)
    second = read_full(key, True, True)
    print(key, 'independent', None if second is None else second['cpWER_percent'], flush=True)
