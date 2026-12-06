"""Use the released 9-channel CPU pair for remaining native 10-channel scenes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp32_b as evaluator

SUBSET = "10ch_unmatch"
NATIVE_SHA = "a5dfe69a0a328f0e31cbbafe89ed1cb221e8ebe1aa59c2f71a980872a972aa6c"
ROOT = evaluator.OUT
NATIVE = Path(evaluator.__file__)


def remaining(folder):
    completed = {int(p.stem) for p in folder.glob("*.json")}
    return sorted(set(range(500)) - completed)


def order():
    while True:
        missing = remaining(ROOT/SUBSET)
        if len(missing) <= 4 or shutil.disk_usage(ROOT).free < 43_200_000_000:
            return
        yield missing[-1]


def publish(path, row):
    target = ROOT/SUBSET/path.name
    wave = path.with_suffix(".npy")
    destination = target.with_suffix(".npy")
    data = np.load(wave, mmap_mode="r", allow_pickle=False)
    assert data.shape == (16000,10) and hashlib.sha256(data.tobytes()).hexdigest() == row["wave_sha256"]
    assert row["scene"] == path.stem and row["identity"] == evaluator.read(ROOT/SUBSET/"000000.json")["identity"]
    assert len(row["hashes"]) == 4 and row["pairs"] == 45
    assert row["steps"] == sum(abs(a-b) for a,b in zip(row["ref"],row["pred"],strict=True))
    assert abs(row["native_us"] - 125*row["steps"]/row["pairs"]) < 1.e-4
    row["scheduler_sha256"] = evaluator.score.file_hash(Path(__file__))
    row["base_evaluator_sha256"] = NATIVE_SHA
    evaluator.put(path,row)
    try:
        os.link(wave,destination)
    except FileExistsError:
        assert destination.read_bytes() == wave.read_bytes()
    try:
        os.link(path,target)
    except FileExistsError:
        existing = evaluator.read(target)
        assert all(existing[k] == row[k] for k in existing if k not in ("seconds","storage_adapter_sha256"))
    wave.unlink()
    path.unlink()


def main():
    assert evaluator.score.file_hash(NATIVE) == NATIVE_SHA and len(os.sched_getaffinity(0)) <= 2
    assert not remaining(ROOT/"9ch_unmatch")
    source = NATIVE.read_text()
    original = "    for ix in range(1 if control else 500):"
    assert source.count(original)==1
    scheduled = source.replace(original,"    for ix in remaining_in_reverse():")
    env = {"__file__":str(NATIVE),"__name__":"native_ten_channel_scheduler","remaining_in_reverse":order}
    exec(compile(scheduled,str(NATIVE),"exec"),env)
    with tempfile.TemporaryDirectory(prefix="ten-suffix-",dir=ROOT) as tmp:
        env.update(OUT=Path(tmp),put=publish)
        env["run"](SUBSET,False)

if __name__ == "__main__":
    main()
