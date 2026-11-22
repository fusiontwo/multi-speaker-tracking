"""Run registered optimizer updates within one persistent wall-clock deadline."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from evaluation.io import digest
from scripts.serial_experiments import save
import json


def terminate_tree(child):
    try:
        os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    end=time.monotonic()+12
    while time.monotonic()<end:
        child.poll()
        try:
            os.killpg(child.pid,0)
        except ProcessLookupError:
            break
        time.sleep(.05)
    else:
        try:
            os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('policy',type=Path);args=parser.parse_args()
    policy=json.loads(args.policy.read_text());out=Path(policy['time_receipt'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fingerprint=digest(args.policy)
        s=json.loads(out.read_text()) if out.exists() else dict(policy_sha256=fingerprint,started=time.time(),attempts=0)
        if s['policy_sha256']!=fingerprint:raise ValueError('The recorded experiment has a different budget or command')
        s['deadline']=s['started']+policy['maximum_wall_seconds'];remaining=s['deadline']-time.time()
        if remaining<=0:
            save(out,dict(s,status='time limit reached'));raise SystemExit(124)
        s.update(status='running',attempts=s['attempts']+1);save(out,s)
        with subprocess.Popen(policy['argv'],start_new_session=True) as child:
            def interrupted(signum,frame):
                raise InterruptedError(signum)
            previous={sig:signal.signal(sig,interrupted) for sig in (signal.SIGTERM,signal.SIGINT)}
            try:
                code=child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                code=124
            except InterruptedError as error:
                code=128+error.args[0]
            finally:
                try:
                    terminate_tree(child)
                finally:
                    for sig,handler in previous.items():signal.signal(sig,handler)
        status={0:'finished',124:'time limit reached',130:'interrupted',143:'interrupted'}.get(code,'failed')
        save(out,dict(s,status=status,exit=code,finished=time.time()))
        raise SystemExit(code)


if __name__=='__main__':main()
