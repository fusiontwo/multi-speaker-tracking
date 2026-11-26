"""Compare the actual Small evaluation inputs with Microsoft's Small and Full release objects."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import requests

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
parser = argparse.ArgumentParser()
parser.add_argument("full_release", type=Path, help="Local copy of Microsoft's 240825.1_eval_full_with_GT.")
args = parser.parse_args()
repo = "microsoft/NOTSOFAR"
revision = "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"
small = Path("benchmark-datasets/eval_set/240629.1_eval_small_with_GT")
full = Path("benchmark-datasets/eval_set/240825.1_eval_full_with_GT")
inputs = []
for lockname, local in (("nsf-audio.json", "nsf-audio"), ("nsf-close.json", "nsf-close")):
    release = json.loads((base / "locks" / lockname).read_text())
    inputs.extend((entry, root / "data" / local / entry["rfilename"]) for entry in release["files"])
assert len({entry["rfilename"] for entry, path in inputs}) == len(inputs) == 779
paths = [Path(entry["rfilename"]) for entry, local in inputs]
keys = [str(prefix / p.relative_to(small)) for p in paths for prefix in (small, full)]
api = f"https://huggingface.co/api/datasets/{repo}/paths-info/{revision}"
objects = {}
with requests.Session() as client:
    for index in range(0, len(keys), 100):
        response = client.post(api, data=[("paths", key) for key in keys[index:index+100]], timeout=40)
        response.raise_for_status()
        for obj in response.json():
            assert obj["type"] == "file" and obj["path"] not in objects
            objects[obj["path"]] = obj
assert set(objects) == set(keys)


def verify(path, obj):
    size = path.stat().st_size
    assert size == obj["size"]
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
            git.update(block)
    value = sha.hexdigest()
    if obj.get("lfs"):
        assert value == obj["lfs"]["oid"]
    else:
        assert git.hexdigest() == obj["oid"]
    return value


rows = []
device_counts = Counter()
for entry, local in inputs:
    name = Path(entry["rfilename"])
    relative = name.relative_to(small)
    earlier, later = objects[str(name)], objects[str(full / relative)]
    before, after = verify(local, earlier), verify(args.full_release / relative, later)
    assert earlier["oid"] == entry["blobId"]
    if entry.get("lfs"):
        assert before == entry["lfs"]["sha256"]
    role = "headsets" if "close_talk" in relative.parts else "single_channel" if relative.suffix == ".wav" else relative.name
    if role == "devices.json":
        old, new = [Counter(json.dumps(r, sort_keys=True) for r in json.loads(path.read_bytes()))
                    for path in (local, args.full_release / relative)]
        device_counts.update(dict(small=old.total(), full=new.total(), common=(old & new).total(),
                                  removed=(old - new).total(), additional=(new - old).total()))
    rows.append(dict(path=str(relative), role=role, small_sha256=before, full_sha256=after,
                     small_git_blob=earlier["oid"], full_git_blob=later["oid"], identical=before == after))
counts = Counter(r["role"] for r in rows)
identical = Counter(r["role"] for r in rows if r["identical"])
assert counts["single_channel"] == 160 and counts["headsets"] == 379 and counts["gt_transcription.json"] == 80
report = dict(official=f"https://huggingface.co/datasets/{repo}/tree/{revision}", small=str(small), full=str(full),
              tested=len(rows), identical=dict(identical), totals=dict(counts), device_entries=dict(device_counts), rows=rows)
(base / "evidence/inputs/nsf-small-full-release.json").write_text(json.dumps(report, indent=2) + "\n")
print({role: (identical[role], n) for role, n in counts.items()}, flush=True)
