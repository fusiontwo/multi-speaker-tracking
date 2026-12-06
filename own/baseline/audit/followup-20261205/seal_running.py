"""Close admission at the ten-minute boundary and preserve an already trained stage."""
import json
import subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
admission=1796485946  # 2026-12-06 00:52:26 KST
def systemctl(*args):
    return subprocess.run(['systemctl','--user',*args],check=True,capture_output=True,text=True).stdout

dispatchers=systemctl('list-units','--state=active,activating,reloading','--no-legend','--plain',
                      'baseline-followup-queue.service','baseline-followup-cpu.service')
for line in dispatchers.splitlines():
    systemctl('stop',line.split()[0])
units=systemctl('list-units','--state=active,activating,reloading','--no-legend','--plain','baseline-dec05-*.service')
for line in units.splitlines():
    name=line.split()[0]
    if name=='baseline-dec05-g6.service':
        cursor=here/'phase-transfer/cursor.json'
        stamp=here/'phase-transfer/sealed-at-admission.json'
        sealed=stamp.exists() and admission<=stamp.stat().st_mtime<admission+5
        if cursor.exists() and (cursor.stat().st_mtime<=admission+5 or sealed):
            state=json.loads(cursor.read_bytes())
            if state['updates']>0:
                print('Already committed stage:',state['stage_name'],state['stage_step'],flush=True)
                continue
    systemctl('stop',name)
