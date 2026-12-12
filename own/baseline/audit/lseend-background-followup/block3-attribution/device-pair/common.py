"""Fixed scope and content-addressed inputs for the single device pair."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[3]
ART = (BASE / ".artifacts").resolve()
PRIOR = HERE.parent / "runs/cpu-if_p9mgv"
A = PRIOR / "A.json"
TREE = ART / "src/lseend/LS-EEND"
CKPT = ART / "models/lseend/ami.ckpt"
REG = ART / "outputs/lseend-paperfaithful-20261202/A/run-dev-S5"
PAYLOAD = HERE/"payload"
PAIR_PY = ART/"env/arraydps-gpu/bin/python"
MEETINGS = ("IB4001","IB4002")
STAGES = ("ff1","retention","convolution","ff2","norm")
LOCKS = ("large-gpu.lock","dicow-second-gpu.lock")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def publish(path, record, replace=False):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        name=f.name
        try:
            json.dump(record,f,indent=2,allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            if replace:
                os.replace(name,path)
            else:
                os.link(name,path)
        finally:
            Path(name).unlink(missing_ok=True)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cpu_source():
    summary=read(PRIOR/"summary.json")
    assert sha(A)==summary["evidence_sha256"]["A"]
    proof=read(A)
    env=proof["environment"]
    assert sha(CKPT)==env["checkpoint_sha256"]=="5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e"
    assert sha(REG/"evaluation.yaml")==env["config_sha256"]
    for name,h in env["source_sha256"].items():
        assert sha(TREE/name)==h
    return proof


def arraypath(uid, key):
    return PAYLOAD / f"{uid}.{key}.npy"
