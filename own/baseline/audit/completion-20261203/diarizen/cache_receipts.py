"""Inventory the interrupted release meeting without running either inference environment."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import ast
import math

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / "diarizen-v2-followup"
DATA = NATIVE / "full-meeting"
UID = "L_R003S03C02"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked_npy(path, first_axis):
    with path.open("rb") as buf:
        assert buf.read(8) == b"\x93NUMPY\x01\x00"
        length, = struct.unpack("<H", buf.read(2))
        header = ast.literal_eval(buf.read(length).decode("ascii").strip())
        assert header["descr"] == "<f4" and header["shape"][0] == first_axis
        assert path.stat().st_size == buf.tell() + 4 * math.prod(header["shape"])
    return sha(path)


def audit():
    folder = DATA / UID / "release"
    historical = folder / "attempt-1796308049707069802"
    recovered = folder / "attempt-1796314521778363666"
    cache = folder / "batch-cache"
    identity = read(cache / "identity.json")
    design = DATA / "preregistration.json"
    row, = [r for r in read(design)["rows"] if r["uri"] == UID]
    assert identity["reg"] == sha(design) and identity["pcm"] == row["pcm_float32_sha256"]
    assert identity["native"] == sha(NATIVE / "full_infer.py") and identity["wrapper"] == sha(HERE / "overnight.py")
    for path in (historical, recovered):
        runtime = read(path / "runtime.json")
        assert runtime["uri"] == identity["uid"] == UID and runtime["side"] == identity["side"] == "release"
        assert runtime["torch_runtime"] == identity["torch"] and runtime["decoded_float32_sha256"] == identity["pcm"]
        assert runtime["reg_sha256"] == identity["reg"] and runtime["python"] == identity["python"]
    stages = {}
    for stage in ("seg", "emb"):
        receipts = sorted(cache.glob(stage + "-*.json"))
        origin = {}
        for i, path in enumerate(receipts):
            assert path.stem == f"{stage}-{i:04d}"
            signature = read(path)
            inputs = signature["inputs"]
            assert len(inputs) == (1 if stage == "seg" else 2)
            count = inputs[0][0][0]
            assert count > 0 and all(shape[0] == count and dtype == "float32" and len(bytes.fromhex(h)) == 32 for shape,dtype,h in inputs)
            blob_hash = checked_npy(path.with_suffix(".npy"), count)
            assert blob_hash == signature["sha256"]
            if stage == "seg":
                assert blob_hash == sha(historical / f"powerset-{i:04d}.npy") == sha(recovered / f"powerset-{i:04d}.npy")
            origin[path.name] = sha(path)
        stages[stage] = dict(committed=len(origin), receipt_hashes=origin)
    assert len(list(historical.glob("powerset-*.npy"))) == stages["seg"]["committed"] == 45
    activity = {key:sha(historical / key) for key in ("hard_activity.npy","filtered_activity.npy")}
    assert activity == {key:sha(recovered / key) for key in activity}
    hist = read(historical / "progress.json")
    replay = read(recovered / "progress.json")
    assert hist["stage"] == replay["stage"] == "embeddings" and hist["total_batches"] == replay["total_batches"] == 177
    assert replay["completed_batches"] <= stages["emb"]["committed"] <= replay["total_batches"]
    return dict(uri=UID, side="release", original_progress=hist, first_restart_progress=replay,
                stages=stages, hard_and_filtered_activity=activity, identity_sha256=sha(cache / "identity.json"),
                next_embedding_zero_based=stages["emb"]["committed"], remaining=177-stages["emb"]["committed"],
                inference_published=(folder/"inference.json").is_file(), paired_stages_published=(folder.parent/"stages.json").is_file())


if __name__ == "__main__":
    result = audit()
    with tempfile.NamedTemporaryFile(mode="w", dir=HERE, delete=False) as output:
        json.dump(result, output, indent=1)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(output.name, HERE / "meeting13-cache.json")
