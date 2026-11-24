"""Recover all 191 listed eight-channel files while independently verifying the eight mirror-only files against OpenSLR."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from huggingface_hub import HfApi
import requests

from evaluation.io import digest
from scripts.acquire_aishell4_training import load_catalog, mix, restore, REV, save

MIRROR = "shenyunhang/AISHELL-4"
MIRROR_REV = "df062e4993eeb9873605f8c74d6fac1db0560799"
OPENSLR = {"trmal": "https://openslr.trmal.net/resources/111",
           "magicdata": "https://openslr.magicdatatech.com/resources/111"}


def catalog(root, roster):
    author=load_catalog(root)
    records={}
    api=HfApi()
    for part in ("train_L","train_M","train_S"):
        for entry in api.list_repo_tree(MIRROR,part+"/wav",repo_type="dataset",revision=MIRROR_REV):
            if not entry.path.endswith(".flac"):
                continue
            sid=Path(entry.path).stem
            if sid not in roster or roster[sid]["partition"]!=part or sid in records:
                raise ValueError(f"Unexpected mirror file {entry.path}")
            first=author.get(entry.path)
            sha=entry.lfs.sha256
            if first and (first["sha256"]!=sha or first["bytes"]!=entry.size):
                raise ValueError(f"Different author and mirror bytes {entry.path}")
            repo,version=("AISHELL/AISHELL-4",REV) if first else (MIRROR,MIRROR_REV)
            records[sid]=dict(path=entry.path,bytes=entry.size,sha256=sha,author_lfs=bool(first),
                              url=f"https://huggingface.co/datasets/{repo}/resolve/{version}/{entry.path}")
    if records.keys()!=roster.keys() or sum(r["author_lfs"] for r in records.values())!=183:
        raise ValueError("Incorrect complete recording catalog")
    return records


def fetch(item, root):
    sid,row=item
    directory=root/Path(row["path"]).parts[0]
    prior=directory/(sid+".json")
    if prior.exists():
        r=json.loads(prior.read_text())
        if r["original_sha256"]!=row["sha256"] or digest(prior.with_suffix(".flac"))!=r["mono_sha256"]:
            raise ValueError(f"Different saved waveform {sid}")
        return sid,r
    for attempt in range(10):
        try:
            with requests.get(row["url"],stream=True,timeout=(30,120)) as response, tempfile.TemporaryFile(dir=directory) as source:
                response.raise_for_status()
                h=hashlib.sha256()
                for block in response.iter_content(1<<20):
                    h.update(block)
                    source.write(block)
                if source.tell()!=row["bytes"] or h.hexdigest()!=row["sha256"]:
                    raise ValueError(f"Truncated or changed source file: {sid}")
                source.seek(0)
                expected=row if row["author_lfs"] else None
                result=mix(SimpleNamespace(name=row["path"],size=row["bytes"]),source,directory,expected)
            return sid,result
        except (OSError,requests.RequestException):
            if attempt==9: raise
            time.sleep(min(2**attempt,30))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","reference_receipt","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--medium-archive",action="store_true",help="Verify the full original 25.5 GB archive against the separate mirror")
    p.add_argument("--archive-mirror", choices=OPENSLR, default="trmal")
    a=p.parse_args()
    roster=json.loads(a.reference_receipt.read_text())
    entries=catalog(a.root,roster["by_recording"])
    if a.medium_archive:
        # A distinct working directory avoids a race with the repository-file acquisition.
        base=a.root/("medium_archive" if a.archive_mirror=="trmal" else "medium_archive_"+a.archive_mirror)
        base.mkdir(exist_ok=True)
        verified=restore(base,"train_M",load_catalog(a.root),False,mirror=OPENSLR[a.archive_mirror],
                         hashes_only=True,connections=8 if a.archive_mirror=="magicdata" else 4)
        for sid,data in verified["audio"].items():
            if data["original_sha256"]!=entries[sid]["sha256"]:
                raise ValueError(f"Original and mirrored compressed waveform differ at {sid}")
        save(a.output,dict(url=verified["url"],archive_sha256=verified["processed_sha256"],bytes=verified["processed_bytes"],
                           full_archive_crc_verified=verified["full_archive_crc_verified"],recordings=verified["audio"]))
        return
    save(a.output.with_name("aishell4_individual_catalog.json"),entries)
    with ThreadPoolExecutor(3) as pool:
        verified={}
        for i,(sid,proof) in enumerate(pool.map(lambda item:fetch(item,a.root),entries.items()),1):
            verified[sid]=proof
            print(i,sid,flush=True)
    save(a.output,dict(references_sha256=digest(a.reference_receipt),publisher_revision=REV,mirror_revision=MIRROR_REV,
                       recordings=verified,author_lfs_matches=183,mirror_lfs_matches=191,
                       remaining_archive_confirmation=sorted(k for k,v in entries.items() if not v["author_lfs"])))


if __name__=="__main__":
    main()
