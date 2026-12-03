"""Resolve one read-only local source or download once to the study data directory."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import tempfile
from functools import partial
from pathlib import Path

from cohort import DEVICE, ROOT, VERSIONS, partition

REV = "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"
BASE = "https://huggingface.co/datasets/microsoft/NOTSOFAR"
INVENTORY = ROOT / "data/inventory.jsonl"

def fetch(job, existing):
    rel, entry = job
    prefix = "local" if rel.parts[0]=="eval_set" else "supplement"
    dest = ROOT / "data" / prefix / rel
    if dest.is_file():
        verify(dest,entry)
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    source = existing / rel
    if source.is_file():
        verify(source,entry)
        if not dest.exists():
            dest.symlink_to(os.path.relpath(source.resolve(),dest.parent))
        return dest
    options = ["--interface",os.environ["DOWNLOAD_INTERFACE"]] if os.getenv("DOWNLOAD_INTERFACE") else []
    remote = f"{BASE}/resolve/{REV}/benchmark-datasets/{rel}"
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix=".partial",delete=False) as temp:
        tmp=Path(temp.name)
    try:
        subprocess.run(["curl",*options,"-fsSL","--retry","4","--connect-timeout","20",remote,"-o",str(tmp)],check=True)
        verify(tmp,entry)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest

def verify(path, entry):
    data = path.read_bytes()
    digest = (hashlib.sha256(data).hexdigest() if "lfs" in entry else
              hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())
    if len(data) != entry["size"] or digest != entry.get("lfs",entry)["oid"]:
        raise ValueError(f"Upstream checksum mismatch: {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--existing",type=Path,default=ROOT.parent/"data/notsofar/raw/benchmark-datasets")
    args = parser.parse_args()
    resolve=partial(fetch,existing=args.existing)
    entries = {}
    for line in args.inventory.read_text().splitlines():
        item = json.loads(line)
        raw = Path(item["path"])
        if len(raw.parts) >= 6 and raw.parts[0] == "benchmark-datasets" and VERSIONS.get(raw.parts[1]) == raw.parts[2]:
            entries[raw.relative_to("benchmark-datasets")] = item
    # Include only actual meeting folders having the specified recording device.
    parents = sorted({p.parent.parent for p in entries if p.parts[-2:] == (DEVICE, "ch0.wav")})
    def jobs(paths):
        return [(p, entries[p]) for p in paths]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        gts = list(pool.map(resolve, jobs([p/"gt_transcription.json" for p in parents])))
        chosen = [p for p, gt in zip(parents, gts) if partition(gt)[2]]
        paths = [p/f for p in chosen for f in ["devices.json", "gt_meeting_metadata.json",
                 *(f"{DEVICE}/ch{i}.wav" for i in range(7))]]
        list(pool.map(resolve, jobs(paths)))
    print(f"Verified {len(parents)} transcripts and {len(chosen)} eligible recordings", flush=True)

if __name__ == "__main__":
    main()
