"""Run one queue entry under its original cgroup limits and today's clock boundary."""
import os, subprocess, sys, time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

name,high,limit,stop,ram,floor,seconds,device,*cmd=sys.argv[1:]
now=datetime.now(ZoneInfo('Asia/Seoul'))
cutoff=datetime.fromisoformat(os.environ.get('BASELINE_CUTOFF','2026-12-05T11:50:00+09:00'))
if cutoff.tzinfo is None:raise ValueError('BASELINE_CUTOFF requires an explicit UTC offset')
remaining=min(int(os.environ.get("BASELINE_SECONDS",seconds)),int(seconds),int((cutoff-now).total_seconds())-2)
if remaining<=20:raise SystemExit(75)
unit='baseline-dec05-'+name
args=['systemd-run','--user','--collect','--unit='+unit,'--working-directory='+os.getcwd(),
      '--setenv=BASELINE_WORKER_UNIT='+unit,'-p','Type=exec','-p','KillMode=control-group',
      '-p','TimeoutStopSec=5','-p','OOMPolicy=stop','-p','Nice=10','-p','IOWeight=25',
      '-p','MemoryHigh='+high+'G','-p','MemoryMax='+limit+'G','-p','MemorySwapMax=0',
      '-p','RuntimeMaxSec='+str(remaining)]
single_window=os.environ.get('BASELINE_SINGLE_WINDOW')=='1'
if single_window:
    args+=['--setenv=BASELINE_SINGLE_WINDOW=1']
if device=='cpu' and name in ('c1','c2') and not single_window:
    args+=['-p','RestartForceExitStatus=75','-p','RestartSec=30']
args+=['/usr/bin/python3','-IB','audit/completion-20261203/resources/bounded.py',name,
       '--high',high,'--limit',limit,'--stop',stop,'--start-ram',ram,'--floor',floor]
if device=='gpu':args.append('--gpu')
subprocess.run([*args,'--',*cmd],check=True)
