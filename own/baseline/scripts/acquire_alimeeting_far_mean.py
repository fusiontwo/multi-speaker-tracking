"""Recover all 20 lossless eight-microphone means from WAVs verified against the original AliMeeting Test archive."""
import argparse
import json
from pathlib import Path
from tarfile import TarInfo
from tempfile import TemporaryDirectory

import requests

from evaluation.io import digest
from scripts.acquire_aishell4_test import acquire
from scripts.acquire_aishell4_training import mix, save

REPO = "ggfox00000/dia-alimeeting-test"
REV = "cef2837c4a1a0762074522c1bbbbb90eb4d1acf5"


def recover(release, dest):
    original = json.loads(release.read_text())
    remote = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",params={"blobs":"true"},timeout=35)
    remote.raise_for_status()
    catalog = remote.json()
    mirror = {r["rfilename"]:r for r in catalog["siblings"]}
    files = {n:r for n,r in original["audio"].items() if "/Test_Ali_far/" in n}
    if catalog["sha"] != REV or len(files) != 20:
        raise ValueError("Changed AliMeeting roster or mirror revision")
    dest.mkdir(parents=True,exist_ok=True)
    records = {}
    for name, feature in sorted(files.items()):
        filename = Path(name).name
        sid = Path(name).stem.rsplit("_",1)[0]
        obj = mirror["audio/far/"+filename]
        expected = feature["archive_member_sha256"]
        if sid in records or obj["lfs"]["sha256"] != expected or feature["channels"] != 8:
            raise ValueError(f"Original WAV differs from pinned transport: {sid}")
        receipt = dest/(sid+".json")
        wave = dest/(sid+".flac")
        if not receipt.is_file():
            with TemporaryDirectory(dir=dest) as scratch:
                root = Path(scratch)
                acquire(obj,root,repo=REPO,revision=REV,local_name=filename)
                entry = TarInfo(sid+".wav")
                entry.size = obj["size"]
                with (root/filename).open("rb") as stream:
                    mix(entry,stream,dest,dict(bytes=entry.size,sha256=expected))
        result = json.loads(receipt.read_text())
        if (result["original_sha256"] != expected or result["mono_sha256"] != digest(wave)
                or result["frames"] != feature["frames"]):
            raise ValueError(f"Corrupt restored input {sid}")
        records[sid] = dict(**result,path=str(wave),member=name,source_bytes=obj["size"])
        print(sid,len(records),flush=True)
    return dict(original_archive_receipt_sha256=digest(release),original_archive_sha256=original["archive_sha256"],
                transport=REPO,revision=REV,operation="Equal gain over all 8 physical PCM16 microphones; exact lossless PCM24",
                recordings=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("release","dest","receipt"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    save(a.receipt,recover(a.release,a.dest))
