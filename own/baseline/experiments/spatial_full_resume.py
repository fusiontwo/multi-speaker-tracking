"""Resume the frozen run in one fresh process per missing recording after OOM.

No model operation, dtype, window, source or numerical setting is changed.
Completed runs remain immutable. Successful mixed-process costs are explicit;
the unmeasured failed attempt/startup overhead must not be presented as measured.
"""
from pathlib import Path
import json,time,subprocess,sys,os,datetime
from evaluation.io import digest,write_jsonl
from experiments.spatial_full_cohort import ROOT,run_recording


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text());plan=json.loads((ROOT/'plan.json').read_text())
    for p,h in protocol['source_hashes'].items():assert digest(p)==h
    assert protocol['plan_sha256']==digest(ROOT/'plan.json')
    if len(sys.argv)==3 and sys.argv[1]=='child':
        run_recording(plan[int(sys.argv[2])],protocol);return
    out=ROOT/'process_recovery';out.mkdir(exist_ok=False)
    recovery=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reason='Original long-lived process exhausted GPU memory at first window of test010 after16 completed recordings',
        change='Fresh process per missing recording only; frozen numerical sources, dtypes, window lengths and seeds unchanged',
        failure_log='results/logs/spatial_full_cohort.log',failure_log_sha256=digest('results/logs/spatial_full_cohort.log'),
        source_sha256=digest(__file__),protocol_sha256=digest(ROOT/'protocol.json'),
        failed_attempt_wall_seconds=None,failed_attempt_note='Not instrumented at original outer process; never replaced by zero or included in an exact total claim',
        commands=[])
    for i,entry in enumerate(plan):
        folder=ROOT/entry['split']/f"{entry['index']:03d}"
        if (folder/'run.json').exists():
            r=json.loads((folder/'run.json').read_text())
            assert r['protocol_sha256']==digest(ROOT/'protocol.json')
            for p,h in r['artifact_hashes'].items():assert digest(folder/p)==h
            continue
        command=[sys.executable,'-m','experiments.spatial_full_resume','child',str(i)]
        start=time.perf_counter()
        with (out/f'{entry["split"]}_{entry["index"]:03d}.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        recovery['commands'].append(dict(command=command,split=entry['split'],index=entry['index'],
            returncode=result.returncode,wall_seconds=time.perf_counter()-start))
        (out/'audit.json').write_text(json.dumps(recovery,indent=2))
        if result.returncode:raise RuntimeError(f'Fresh process failed: {folder}')
        print(json.dumps(recovery['commands'][-1]),flush=True)
    runs=[json.loads((ROOT/e['split']/f'{e["index"]:03d}'/'run.json').read_text()) for e in plan]
    for split in ['dev','test']:
        write_jsonl(ROOT/split/'predictions.jsonl',[json.loads((ROOT/e['split']/f'{e["index"]:03d}'/'prediction.json').read_text()) for e in plan if e['split']==split])
    inner={(r['entry']['split'],r['entry']['index']):r['additional_wall_seconds'] for r in runs}
    subprocess_overhead=sum(c['wall_seconds']-inner[(c['split'],c['index'])] for c in recovery['commands'])
    assert subprocess_overhead>=0
    completion=dict(status='completed',recordings=len(runs),windows=sum(len(r['windows']) for r in runs),
        batch_wall_seconds=sum(inner.values())+subprocess_overhead,
        batch_wall_scope='Sum successful recording processing plus measured fresh-child startup/exit overhead. Excludes unmeasured initial startup, OOM attempt and operator downtime; not elapsed campaign time or failure-inclusive latency.',
        measured_fresh_process_overhead_seconds=subprocess_overhead,unmeasured_failure_cost=True,
        recovery_audit_sha256=digest(out/'audit.json'),protocol_sha256=digest(ROOT/'protocol.json'),
        source_hashes=protocol['source_hashes'],full_MCA_reproduction=False)
    (ROOT/'completion.json').write_text(json.dumps(completion,indent=2));print(json.dumps(completion,indent=2),flush=True)


if __name__=='__main__':main()
