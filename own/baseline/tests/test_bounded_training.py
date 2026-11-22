import json
from pathlib import Path
import subprocess
import sys


def test_training_expiry_reaches_worker_and_persists_across_retries(tmp_path):
    marker=tmp_path/'worker_stopped'
    ready=tmp_path/'worker_ready'
    worker=tmp_path/'worker.py'
    worker.write_text(
        'import signal, sys, time\nfrom pathlib import Path\n'
        'def stop(sig,frame):\n    Path(sys.argv[1]).touch()\n    raise SystemExit(0)\n'
        'signal.signal(signal.SIGTERM,stop)\nPath(sys.argv[2]).touch()\ntime.sleep(45)\n')
    trainer=tmp_path/'trainer.py'
    trainer.write_text(
        'import signal, subprocess, sys\n'
        'worker=subprocess.Popen([sys.executable,*sys.argv[1:]])\n'
        'def stop(sig,frame):\n    worker.wait(timeout=3)\n    raise SystemExit(0)\n'
        'signal.signal(signal.SIGTERM,stop)\nsignal.pause()\n')
    receipt=tmp_path/'run.json'
    policy=tmp_path/'policy.json'
    policy.write_text(json.dumps(dict(maximum_wall_seconds=.8,time_receipt=str(receipt),
        argv=[sys.executable,str(trainer),str(worker),str(marker),str(ready)])))
    command=[sys.executable,'-m','scripts.bounded_training',str(policy)]
    assert subprocess.run(command,timeout=20).returncode==124
    first=json.loads(receipt.read_text())
    assert ready.is_file() and marker.is_file() and first['status']=='time limit reached'
    assert subprocess.run(command,timeout=3).returncode==124
    retry=json.loads(receipt.read_text())
    assert retry['deadline']==first['deadline'] and retry['attempts']==1
