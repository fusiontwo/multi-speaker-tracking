"""Run the changed companion only after the full immutable score receipts exist."""
import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(HERE.parent),str(ROOT/"audit/dicow-direct-20261203")]
import speakers
import direct

def main():
    for side in ("a","b"):
        if not (HERE.parent/f"speakers/nsf-diar-{side}.json").is_file() or not any(
            (base/f"nsf-diar-{side}.json").is_file() for base in (HERE.parent/"recovery/verified", speakers.BOUND)
        ):
            raise RuntimeError(f"Missing full DiariZen score or speaker receipt for {side}")
    results={}
    progress=HERE/"retained-sides.json"
    retained=speakers.load(progress) if progress.exists() else {}
    for side in ("a","b"):
        source=HERE.parent/"recovery/verified"/f"nsf-diar-{side}.json"
        receipt=speakers.load(source if source.is_file() else speakers.BOUND/f"nsf-diar-{side}.json")
        details=speakers.load(HERE.parent/f"speakers/nsf-diar-{side}.json")
        changed,=details["changed_companions"]
        assert changed["natural"]==changed["padded"][:1] and details["items"]==777
        last,companion=changed["padded"]
        sid,= [k for k,v in receipt["per_session"].items() if v["cut_id"]==last[0]]
        old_file=Path(receipt["table"]).parent/"wer"/sid/"tcp_wer_hyp.json"
        assert direct.sha(old_file)==receipt["per_session"][sid]["hyp_sha256"]
        old=[s for s in speakers.load(old_file) if str(s["speaker"])==last[1]]
        if side in retained:
            prior=retained[side]
            native=Path(prior['padded_file'])
            restored=[s for s in speakers.load(native) if str(s['speaker'])==last[1]]
            assert prior['padded_sha256']==direct.sha(native) and prior['padded']==restored
            assert prior['old']==old and prior['source']==last and prior['companion']==companion
            assert prior['identical']==(restored==old) and prior['session']==sid
            results[side]=prior
            continue
        tree,python,_=direct.install(side)
        cmd=receipt["command"]
        assert Path(cmd[0])==python and Path(cmd[1])==tree/"src/main.py"
        work=Path(tempfile.mkdtemp(prefix=side+"-",dir=HERE))
        env=direct.environment(tree,side,work)
        env["DICOW_BOUND_TAIL"]=json.dumps([last,companion])
        with ExitStack() as stack:
            for lock in ("large-gpu.lock","dicow-second-gpu.lock"):
                file=stack.enter_context((direct.ROOT/lock).open("rb"))
                fcntl.flock(file,fcntl.LOCK_EX)
            gpu=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True).strip().split(", ")
            clients=subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
            assert not clients and int(gpu[1])>=14848 and shutil.disk_usage(work).free>=42_150_000_000
            env["CUDA_VISIBLE_DEVICES"]=gpu[0]
            with (work/"decode.log").open("x") as log:
                subprocess.run([cmd[0],str(HERE/"view.py"),*cmd[1:]],env=env,cwd=work,stdout=log,
                               stderr=subprocess.STDOUT,timeout=720,check=True)
        fresh,=[p for p in work.rglob("tcp_wer_hyp.json") if p.parent.name==sid]
        new=[s for s in speakers.load(fresh) if str(s["speaker"])==last[1]]
        results[side]=dict(identical=new==old,source=last,companion=companion,session=sid,old=old,padded=new,
                           old_file=str(old_file),padded_file=str(fresh),padded_sha256=direct.sha(fresh))
        if new!=old:
            import independent
            from decimal import Decimal
            old_full=json.loads(old_file.read_bytes(),parse_float=Decimal)
            new_full=json.loads(fresh.read_bytes(),parse_float=Decimal)
            replaced=[s for s in old_full if str(s["speaker"])!=last[1]]+[s for s in new_full if str(s["speaker"])==last[1]]
            reference=json.loads((old_file.parent/"ref.json").read_bytes(),parse_float=Decimal)
            counts,_=independent.compute(reference,replaced)
            results[side]["padded_diagnostic_counts"]=counts
            results[side]["old_counts"]={k:receipt["per_session"][sid][k] for k in independent.KEYS}
        p=HERE/"results.tmp"
        p.write_text(json.dumps(results,indent=2)+"\n")
        p.replace(progress)
    assert set(results)=={'a','b'}
    p=HERE/'results.tmp'
    p.write_text(json.dumps(results,indent=2)+'\n')
    p.replace(HERE/'results.json')

if __name__=="__main__":
    main()
