"""Summarize the observed host and this run's unit counters before the deadline stop."""
import collections
import datetime
import json
import os
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[2]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
run=root/'runs'/rid
events=[json.loads(s) for s in (run/'logs/recovery_queue.jsonl').read_text().splitlines() if s.strip()]
records=[json.loads(s) for s in (run/'logs/resource_progress.jsonl').read_text().splitlines() if s.strip()]
units={}
for name in ['proposal-overnight-20261203-safe','proposal-overnight-astra-serial','proposal-overnight-astra-selective','proposal-overnight-astra-enrollment','proposal-overnight-scores','proposal-overnight-snapshot']:
    fields=['Result','ActiveState','CPUQuotaPerSecUSec','ControlGroup','MemoryCurrent','MemoryPeak','MemorySwapCurrent','MemorySwapPeak','MemoryMax','MemorySwapMax']
    result=subprocess.run(['systemctl','--user','show',name,*[f'--property={k}' for k in fields]],capture_output=True,text=True)
    data=dict(v.split('=',1) for v in result.stdout.splitlines() if '=' in v)
    group=data.get('ControlGroup')
    if group:
        counters=Path('/sys/fs/cgroup')/group.lstrip('/')/'memory.events'
        if counters.is_file():
            data['memory_events']={k:int(v) for k,v in (s.split() for s in counters.read_text().splitlines())}
    j=subprocess.run(['journalctl','--user','--no-pager','-o','cat','--since','2026-12-03 23:39:24','-u',name],capture_output=True,text=True)
    data['completed_unit_resource_messages']=[s for s in j.stdout.splitlines() if 'memory peak' in s and 'Consumed' in s]
    units[name]=data
memory=[v['available_ram_kib']/1024**2 for v in records if 'available_ram_kib' in v]
stops=[v for v in events if v['state']=='resource_or_deadline_stop']
summary=dict(timestamp=datetime.datetime.now().astimezone().isoformat(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             host_minimum_available_gib=min(memory) if memory else None,host_minute_samples=len(memory),
             stops_for_pressure_or_cutoff=dict(collections.Counter(s.get('job') for s in stops)),
             jobs_deferred_after_preflight=dict(collections.Counter(s.get('job') for s in events if s['state']=='deferred_headroom')),
             units=units,notes='Counters describe the current activation of the named unit. Completed unit lifetimes are included from the journal where available. Global pressure is not evidence of the cause of the earlier reboot.')
p=run/'environment/final_resource_receipt.json';t=p.with_suffix('.partial');t.write_text(json.dumps(summary,indent=2)+'\n');t.replace(p)
