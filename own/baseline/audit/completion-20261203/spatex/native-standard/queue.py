"""Wait for the bound corrected run, then acquire the two shared GPU leases."""
from contextlib import ExitStack
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
COR = HERE.parents[2] / "spatex-full-pair-training/direction/corrected"
sys.path.insert(0,str(COR))
import queue_job as prior
import service
from local import ART, read, dump

def main():
    expected = (COR/"submitted").read_text().split()[1]
    stage = "eval-standard-heldout"
    while True:
        state = read(COR/"status.json")
        assert state["attempt"] == expected
        if state["phase"] == "incomplete":
            raise RuntimeError("The corrected comparison is incomplete")
        if state["phase"] == "complete":
            with ExitStack() as stack:
                try:
                    handles = []
                    for lock in service.LOCKS:
                        file = stack.enter_context((ART/lock).open("rb"))
                        fcntl.flock(file,fcntl.LOCK_EX | fcntl.LOCK_NB)
                        handles.append(file.fileno())
                except BlockingIOError:
                    pass
                else:
                    gpu = service.probe()
                    if service.admitted(gpu) and shutil.disk_usage(HERE).free >= 42_150_000_000:
                        prior.verify_frozen()
                        if not prior.pending():
                            job = Path(tempfile.mkdtemp(dir=HERE,prefix="run-"))
                            service.HERE = HERE
                            service.stage_run(job,stage,gpu,time.monotonic()+120,handles)
                            dump(HERE/"result.json",dict(receipt=str(job/stage/"done.json")))
                            return
        time.sleep(45)

if __name__ == "__main__":
    main()
