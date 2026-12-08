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
    steps = [r["step"] for r in rows]
    if steps and (steps[0] < 1 or any(a >= b for a, b in zip(steps, steps[1:]))):
        raise ValueError("Gemma commit journal contains repeated or reversed updates")
    return rows, raw[:end], end != len(raw)


def reconcile(path, history):
    rows, prefix, torn = read_commits(path)
    if rows and rows[-1]["step"] > len(history):
        raise ValueError("Gemma journal extends past the restored optimizer checkpoint")
    if len(rows) == len(history) and not torn:
        return
    recorded = {r["step"]:line for r,line in zip(rows,prefix.splitlines(keepends=True),strict=True)}
    ordered = []
    for i,entry in enumerate(history):
        if i+1 in recorded:
            ordered.append(recorded[i+1])
            continue
        if entry["step"] != i+1:
            raise ValueError("Nonconsecutive optimizer history in Gemma checkpoint")
        # The checkpoint contains training time and CE. Save latency and wall time
        # were written after the checkpoint, so neither can be recovered.
        recovered = dict(step=i+1, at=None, train=entry["seconds"], save=None,
                         ce=fmean(entry["loss"]), recovered_from_checkpoint=True)
        if "task_counts" in entry:
            recovered["task_counts"] = entry["task_counts"]
        ordered.append((json.dumps(recovered)+"\n").encode())
    with NamedTemporaryFile(dir=path.parent, prefix=".gemma-journal-", delete=False) as out:
        pending = Path(out.name)
        try:
            out.writelines(ordered)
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
