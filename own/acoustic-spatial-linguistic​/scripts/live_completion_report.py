import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/completion_20261116'
os.nice(10)
previous=None;updated=0
with (ROOT/'logs/completion_report.log').open('a') as log:
    while True:
        state=(RUN/'state.json').read_text() if (RUN/'state.json').exists() else '{}'
        runner=json.loads((RUN/'runner.json').read_text()) if (RUN/'runner.json').exists() else {}
        ended=runner.get('status') not in [None,'running']
        if ended or state!=previous or time.time()-updated>=180:
            subprocess.run([sys.executable,'-m','aslbench.completion_report','--run',str(RUN),
                '--prior',str(ROOT/'results/recovery_20261116')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=120)
            previous=state;updated=time.time()
        if ended:break
        time.sleep(30)
