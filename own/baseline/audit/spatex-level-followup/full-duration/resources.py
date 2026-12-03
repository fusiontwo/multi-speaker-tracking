import datetime, json, os, pathlib, subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[3]
assert Path.cwd()==root and os.sched_getaffinity(0)=={8,9}
active=subprocess.check_output(['systemctl','--user','list-units','--state=running','--type=service','--no-legend','--no-pager'],text=True)
jobs=[]
for proc in Path('/proc').glob('[0-9]*'):
    try:
        cwd=(proc/'cwd').resolve(strict=True)
        argv=(proc/'cmdline').read_bytes().decode(errors='replace').split('\0')
        if Path(argv[0]).name.startswith('python') and (str(root) in str(cwd) or any('/audit/' in a or 'speech-official' in a for a in argv[:5])):
            jobs.append(dict(pid=int(proc.name),cwd=str(cwd),exe=argv[0],script=next((a for a in argv[1:] if a.endswith('.py')),None),
                             affinity=sorted(os.sched_getaffinity(int(proc.name)))))
    except (OSError,IndexError): pass
assert not any((x['script'] or '').endswith('/full-duration/experiment.py') for x in jobs)
print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cwd=str(root),affinity=sorted(os.sched_getaffinity(0)),
                     active_units=[l.split()[0] for l in active.splitlines() if any(w in l for w in ('diarizen','nemo','dicow','phasecoder','spatex'))],
                     load=os.getloadavg(),meminfo=Path('/proc/meminfo').read_text().splitlines()[:5],jobs=jobs),indent=2))
