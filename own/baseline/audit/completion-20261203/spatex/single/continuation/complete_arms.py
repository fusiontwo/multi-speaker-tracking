"""Resume the two registered CPU arms without charging time spent waiting for memory or the lock."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[2]
ROOT=AUDIT.parents[1]
OUT=ROOT/".artifacts/outputs/spatex-fixed4-single-radial-20261203/bounded-epoch-2"
PYTHON=ROOT/".artifacts/env/spatex-train-gpu/bin/python"
LIMIT=5400
LEDGER=HERE/"arm-leases.json"
PRESSURE="Stopped supplementary worker to return memory to primary services."
PRIMARY_ID="6bb27dc5ff0648518f00c11fdf865534"

def read(p):
    return json.loads(p.read_bytes())

def save(data):
    tmp=LEDGER.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(LEDGER)

def initial():
    start=(OUT/"release85-scores.json").stat().st_mtime
    events=subprocess.check_output(["journalctl","--user","_SYSTEMD_INVOCATION_ID="+PRIMARY_ID,"-o","json"],text=True)
    halt,=[v for v in map(json.loads,events.splitlines()) if v.get("MESSAGE")==PRESSURE]
    end=int(halt["__REALTIME_TIMESTAMP"])/1e6
    assert start<end<start+LIMIT
    return [dict(arm="original",phase="train",start=start,end=end,charged=end-start,
                 result="pressure",invocation=PRIMARY_ID)]

def completed(arm,phase):
    if phase=="evaluate":
        return (OUT/(arm+"-scores.json")).is_file()
    state=OUT/arm/"progress.json"
    if state.is_file():
        progress=read(state)
        assert [u["global_step"] for u in progress]==list(range(751,751+len(progress)))
        assert len(progress)<=8 and (OUT/arm/"resume.pt").is_file()
        return len(progress)==8
    return False

def available():
    line=next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
    return int(line.split()[1])*1024

def active_runtime(start,end,invocation,unit="spatex-fixed4-single-arm-completion-1203"):
    elapsed=0.0
    cursor=start
    paused=False
    for line in (AUDIT/"resources/events.jsonl").read_text().splitlines():
        event=json.loads(line)
        if event["unit"]!=unit or event["invocation"]!=invocation or event["at"]>end:
            continue
        if event["at"]>start:
            if not paused:
                elapsed+=event["at"]-cursor
            cursor=event["at"]
        paused=event["action"]=="freeze"
    return max(0.0,elapsed+(0.0 if paused else end-cursor))

def run_stage(arm,phase,leases):
    while not completed(arm,phase):
        used=sum(float(row["charged"]) for row in leases if row["arm"]==arm)
        left=math.floor(LIMIT-used)
        if left<=0:
            return
        with (AUDIT/"large-cpu-training.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            while available()<23*2**30 or shutil.disk_usage(ROOT).free<43_200_000_000:
                time.sleep(15)
            logfile=HERE/f"lease-{len(leases):02d}-{arm}-{phase}.log"
            start=time.time()
            attempt=dict(arm=arm,phase=phase,start=start,invocation=os.environ.get("INVOCATION_ID"),
                         log=logfile.name,reserved=left)
            leases.append(attempt)
            save(leases)
            with logfile.open("a") as log:
                p=subprocess.run(["timeout","--kill-after=10",str(left),"taskset","-c","6,7",
                                  "/usr/bin/python3","-B",str(AUDIT/"spatex/host_guard.py"),
                                  str(PYTHON),"-IB",str(HERE/"matched_arm.py"),"--arm",arm,"--phase",phase],
                                  stdout=log,stderr=subprocess.STDOUT)
            end=time.time()
            lines=logfile.read_text(errors="replace")
            outcome="complete" if p.returncode==0 else "error"
            if PRESSURE in lines or "Host needs 23 GiB" in lines:
                outcome="pressure"
            elif p.returncode in (124,137) and end-start>=left-1:
                outcome="budget"
            attempt.update(end=end,charged=min(left,active_runtime(start,end,attempt["invocation"])),exit=p.returncode,result=outcome)
            save(leases)
        if outcome=="complete":
            assert completed(arm,phase)
            return
        if outcome!="pressure":
            return
        # Allow externally growing allocations to settle before another admission.
        time.sleep(30)

def recover_accounting(leases):
    if not leases or "charged" in leases[-1]:
        return
    interrupted=leases[-1]
    entries=subprocess.check_output(["journalctl","--user","-u","spatex-fixed4-single-arm-completion-1203",
                                     "--since","@"+str(int(interrupted["start"])),"-o","json"],text=True)
    terminal=[int(r["__REALTIME_TIMESTAMP"])/1e6 for r in map(json.loads,entries.splitlines())
              if (r.get("USER_INVOCATION_ID")==interrupted["invocation"] or
                  r.get("INVOCATION_ID")==interrupted["invocation"])
              and r.get("MESSAGE_ID") in (
                  "be02cf6855d2428ba40df7e9d022f03d","9d1aaa27d60140bd96365438aad20286",
                  "98e322203f7a4ed290d09fe03c09fe15","d9b373ed55a64feb8242e02dbe79a49c",
                  "ae8f7b866b0347b9af31fe1c80b127c0")]
    end=min(terminal,default=time.time())
    interrupted.update(end=end,charged=min(interrupted["reserved"],active_runtime(interrupted["start"],end,interrupted["invocation"])),
                       result="interrupted",accounting="journal exit" if terminal else "conservative upper bound")
    save(leases)

def main():
    leases=read(LEDGER) if LEDGER.exists() else initial()
    recover_accounting(leases)
    save(leases)
    # Finish equal sample exposures before spending either remaining arm allowance on inference.
    for phase in ("train","evaluate"):
        for arm in ("original","radial"):
            if phase=="evaluate" and not completed(arm,"train"):
                continue
            run_stage(arm,phase,leases)
            subprocess.run([sys.executable,"-IB",str(HERE/"recheck.py")],check=True)
    if all(completed(arm,"evaluate") for arm in ("original","radial")) and not (HERE/"result.json").exists():
        with (AUDIT/"large-cpu-training.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            subprocess.run(["taskset","-c","6,7",str(PYTHON),"-IB",str(HERE/"run.py")],check=True)

if __name__=="__main__":
    with (HERE/"coordinator.lock").open("a") as control:
        try:
            fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("The matched-arm coordinator is already active")
        main()
