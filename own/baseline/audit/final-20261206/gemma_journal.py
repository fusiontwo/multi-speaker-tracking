"""Reconcile the Gemma training receipt with its atomic optimizer checkpoint at restart."""
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile


def read_commits(path):
    raw = path.read_bytes() if path.is_file() else b""
    end = raw.rfind(b"\n") + 1
    rows = [json.loads(line) for line in raw[:end].splitlines()]
    if any(row["step"] != i for i, row in enumerate(rows, 1)):
        raise ValueError("Gemma commit journal has a nonconsecutive completed update")
    return rows, raw[:end], end != len(raw)


def reconcile(path, history):
    rows, prefix, torn = read_commits(path)
    if len(rows) > len(history):
        raise ValueError("Gemma journal extends past the restored optimizer checkpoint")
    if len(rows) == len(history) and not torn:
        return
    extra = []
    for i in range(len(rows), len(history)):
        entry = history[i]
        if entry["step"] != i+1:
            raise ValueError("Nonconsecutive optimizer history in Gemma checkpoint")
        # The checkpoint contains training time and CE. Save latency and wall time
        # were written after the checkpoint, so neither can be recovered.
        extra.append(dict(step=i+1, at=None, train=entry["seconds"], save=None,
                          ce=fmean(entry["loss"]), recovered_from_checkpoint=True))
    with NamedTemporaryFile(dir=path.parent, prefix=".gemma-journal-", delete=False) as out:
        pending = Path(out.name)
        try:
            out.write(prefix)
            for row in extra:
                out.write((json.dumps(row)+"\n").encode())
            out.flush()
            os.fsync(out.fileno())
            os.replace(pending,path)
        finally:
            pending.unlink(missing_ok=True)
    fd = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
