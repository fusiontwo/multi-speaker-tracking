"""Check cross-split audio identity on every AMI-Mix and VoxConverse recording, including held-out tests."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import soundfile as sf

from evaluation.io import digest, read_jsonl


def pcm(path):
    h=hashlib.sha256()
    with sf.SoundFile(path) as f:
        rate,channels,frames=f.samplerate,f.channels,len(f)
        for block in f.blocks(blocksize=131072,dtype="int32",always_2d=True):
            h.update(block.astype("<i4",copy=False).tobytes())
    return dict(sample_rate=rate,channels=channels,frames=frames,int32le_pcm_sha256=h.hexdigest())


def check(manifest):
    rows=read_jsonl(manifest)
    vox=read_jsonl("data_external/beyond_voxconverse/manifest.jsonl")
    tests=[s for s in vox if s["split"]=="test"]
    for sid in json.loads(Path("data_external/ami_ihm_development/test.json").read_text())["sessions"]:
        tests.append(dict(dataset="ami-mix",session=sid,split="test",recordings=[dict(audio_paths=[f"data_external/ami_ihm/{sid}.flac"])]))
    by_digest=defaultdict(list)
    inventory={}
    for s in rows+tests:
        rec,=s["recordings"]
        path,=rec["audio_paths"]
        result=pcm(path)
        identity=s["dataset"]+"/"+s["session"]
        if identity in inventory:
            raise ValueError("Repeated corpus recording")
        inventory[identity]=dict(path=path,split=s["split"],**result)
        by_digest[result["sample_rate"],result["channels"],result["frames"],result["int32le_pcm_sha256"]].append(identity)
    duplicates=[v for v in by_digest.values() if len({inventory[k]["split"] for k in v})>1]
    if len(rows)!=350 or len(tests)!=248 or duplicates:
        raise ValueError(f"Incorrect roster or shared complete decoded audio across partitions: {duplicates}")
    return dict(train_dev_manifest_sha256=digest(manifest), recordings=inventory, cross_split_duplicates=duplicates,
                train_dev_recordings=len(rows),held_out_test_recordings=len(tests),
                scope="Full decoded waveform equality at native sample rate/channels. This check cannot detect a shared excerpt or the same person in different recordings.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report=check(a.manifest)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(len(report["recordings"]),report["cross_split_duplicates"])
