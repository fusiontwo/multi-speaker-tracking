"""Refresh local evidence pages while the durable queue is active."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=(ROOT/'results/latest').resolve() if (ROOT/'results/latest').exists() else ROOT/'results/overnight_20261116'
os.nice(10)
last_state=None;last_report=0
with (ROOT/'logs/live_report.log').open('a') as log:
    while True:
        state=(RUN/'state.json').read_text() if (RUN/'state.json').exists() else '{}'
        if state!=last_state or time.time()-last_report>=300:
            subprocess.run([sys.executable,'-m','aslbench.report','--run',str(RUN)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=240)
            last_state=state;last_report=time.time()
        if (RUN/'runner.json').exists():
            runner=json.loads((RUN/'runner.json').read_text())
            if runner.get('status')!='running':
                subprocess.run([sys.executable,'-m','aslbench.report','--run',str(RUN)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=240)
                break
        time.sleep(30)
