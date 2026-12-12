"""Shared, accelerator-free job plan and receipt handling."""

from pathlib import Path
import hashlib
import json
import os
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ART = BASE / ".artifacts"
OUT = HERE / "run"
HISTORY = ART / "outputs/phasecoder-1p5m-retrain-20261202/gates/gate3-rotation.json"
CHUNK = 12000
RADII = {"small": 0.035, "train": 0.045, "large": 0.09}
LOCKS = ("large-gpu.lock", "dicow-second-gpu.lock")
CELLS = [f"{yaw}_{spacing}" for yaw in ("known", "novel") for spacing in RADII]


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    with tempfile.NamedTemporaryFile(dir=p.parent, mode="w", delete=False) as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def folder(k, step, root=OUT):
    return root / f"K{k}" / f"step-{step:06d}"


def low_information(metrics):
    for c in CELLS:
        aligned, deranged = metrics[c + "_correct"], metrics[c + "_deranged"]
        if (
            max(aligned["acc10"], aligned["full_acc10"]) > 10
            or aligned["classes"] > 2
            or abs(aligned["full_acc10"] - deranged["full_acc10"]) > 3
        ):
            return False
    return True


def next_chunk(root=OUT):
    for k in (8, 16):
        for end in range(CHUNK, k * CHUNK + 1, CHUNK):
            loc = folder(k, end, root)
            if not loc.exists():
                return k, end, "pending"
            receipt = read(loc / "result.json")
            if receipt["K"] != k or receipt["step"] != end or not receipt["verified"]:
                raise ValueError(f"Invalid chunk receipt {loc}")
        if k == 8 and all(
            low_information(read(folder(8, n, root) / "result.json")["metrics"]) for n in (84000, 96000)
        ):
            return None, None, "K16_skipped_registered_futility"
    return None, None, "both_complete"
