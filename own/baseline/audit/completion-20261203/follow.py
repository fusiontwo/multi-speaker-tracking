"""Refresh the local condition ledger while the authorized reproduction jobs run."""
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
units=['dicow-direct-20261203','dicow-independent-dp-nsf-1203','dicow-speaker-attribution-1203',
       'spatex-fixed4-enrolled-activity-gate3','spatex-cpu-checkpointed-controls-1203',
       'spatex-ditd-pair-metadata-1203','spatex-single-population-reaudit-1203',
       'phasecoder-bound-collapse-replay-1203','phasecoder-real-g3-bound-1203','phasecoder-real-g3-counters-1203',
       'phasecoder-real-g3-paired-verdict-1203','diarizen-v2-aishell4-full-cpu']
while True:
    subprocess.run([sys.executable,'-B',str(HERE/'status.py')],cwd=HERE.parents[1],check=True)
    states=subprocess.check_output(['systemctl','--user','show','--property=ActiveState','--value',*units],text=True)
    if not any(s in ('active','activating','reloading','deactivating') for s in states.splitlines()):
        break
    time.sleep(300)
