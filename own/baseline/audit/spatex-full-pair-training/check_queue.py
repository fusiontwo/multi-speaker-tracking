"""Run the real queue loop on private lock files with CPU-only stage doubles."""
import contextlib
import fcntl
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import service


def check(root, fail):
    root.mkdir()
    job=root/'run-test'
    job.mkdir()
    for name in service.LOCKS:
        (root/name).touch()
    stages=['first','second']
    idle=dict(uuid='mock',free_mib=14000,compute_pids=[])
    busy=dict(idle,compute_pids=[127])
    probes=iter([busy,idle,idle])
    entered=[]
    reports=[]
    yielded=[]

    def check_locks(held):
        for name in service.LOCKS:
            with (root/name).open('rb') as f:
                try:
                    fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    assert held
                else:
                    assert not held

    def work(job_arg,name,g,deadline,fds):
        assert job_arg==job and g==idle and len(fds)==2
        assert 0 < deadline-service.time.monotonic() <= service.SLICE
        check_locks(True)
        entered.append(name)
        if fail:
            raise RuntimeError('synthetic worker failure')

    def sleep(seconds):
        check_locks(False)
        assert seconds==30
        yielded.append(seconds)

    with contextlib.ExitStack() as stack:
        for k,v in dict(HERE=root, ART=root, STAGES=stages, probe=lambda:next(probes),
                        stage_run=work, verify_frozen=lambda:None, sha=lambda p:service.HOLD,
                        publish=lambda j,error=None:reports.append(error)).items():
            stack.enter_context(patch.object(service,k,v))
        stack.enter_context(patch.object(service.time,'sleep',sleep))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        try:
            service.queue(job)
        except RuntimeError as exc:
            assert fail and str(exc)=='synthetic worker failure'
            service.failed(job,str(exc))
    check_locks(False)
    events=[json.loads(line) for line in (job/'events.jsonl').read_text().splitlines()]
    charges=[json.loads(line) for line in (job/'leases.jsonl').read_text().splitlines()]
    assert all(e['utc'] for e in events+charges)
    assert [e['id'] for e in charges[::2]]==[e['id'] for e in charges[1::2]]
    assert service.charged(job)>0 and not (job/'in-flight.json').exists()
    assert any(e.get('waiting_for')=='idle GPU' for e in events)
    assert reports==(['synthetic worker failure'] if fail else [None])
    assert entered==(stages[:1] if fail else stages) and len(yielded)==len(entered)
    assert events[-1]['phase']==('incomplete' if fail else 'complete')
    return dict(terminal=events[-1]['phase'],worker_calls=len(entered),
                charged_leases=len(charges)//2,unlocked_waits=len(yielded))


if __name__=='__main__':
    with TemporaryDirectory(dir=service.HERE) as scratch:
        results={k:check(Path(scratch)/k,k=='failure') for k in ('success','failure')}
    print(json.dumps(dict(private_locks=True,actual_gpu_calls=0,results=results),indent=2))
