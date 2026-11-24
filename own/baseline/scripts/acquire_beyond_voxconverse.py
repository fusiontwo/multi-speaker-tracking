"""Recover complete VoxConverse v0.3 splits and freeze an 80:20 recording split for fine-tuning."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import requests
import soundfile as sf

from evaluation.http_range_stream import RangeStream
from evaluation.io import digest, write_jsonl

COMMIT = "24bf60be297701cd7e4ef18550c6d390c1b87365"
BASE = "https://mm.kaist.ac.kr/datasets/voxconverse/data/"
MD5 = {"dev": "2a6e07e7473d9841abb132554a698a36", "test": "834558bbd9b1ffd2d4893181556ceddd"}


def corpus(split, refs, root):
    url = BASE + f"voxconverse_{split}_wav.zip"
    path = root / f"{split}.zip"
    if not path.exists():
        partial = path.with_suffix(".partial")
        with RangeStream(url+"?revision=03", connections=4, chunk_bytes=4<<20) as remote, partial.open("wb") as f:
            while block := remote.read(4<<20):
                f.write(block)
        with partial.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != MD5[split]:
                raise ValueError(f"Publisher checksum differs for {split}")
        partial.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest() != MD5[split]:
            raise ValueError(f"Incorrect local archive {path}")
    names = sorted(refs, key=lambda s: hashlib.sha256(("2026/"+s).encode()).digest())
    train = set(names[:int(.8*len(names))])
    data, excluded, sources = [], {}, {}
    with ZipFile(path) as z:
        members = {Path(n).stem:n for n in z.namelist() if n.endswith(".wav") and "__MACOSX" not in n}
        if set(refs) != set(members):
            raise ValueError(f"Original annotation and audio rosters differ in {split}")
        for sid, ref in sorted(refs.items()):
            turns=[]
            for line in ref.decode().splitlines():
                label = line.split()
                if label[0]!="SPEAKER" or label[1] != sid:
                    raise ValueError(f"Incorrect annotation id {sid}")
                onset=float(label[3])
                turns.append(dict(speaker=label[7], start=onset, end=onset+float(label[4])))
            nspk=len({r["speaker"] for r in turns})
            target=root/split/(sid+".wav")
            target.parent.mkdir(exist_ok=True)
            payload=z.read(members[sid])
            h=hashlib.sha256(payload).hexdigest()
            if target.exists():
                if digest(target)!=h: raise ValueError(f"Changed original audio {sid}")
            else:
                target.write_bytes(payload)
            info=sf.info(target)
            if (info.channels,info.samplerate)!=(1,16000): raise ValueError("Unexpected source format")
            fold="test" if split=="test" else ("train" if sid in train else "dev")
            sources[sid]=dict(fold=fold, audio_sha256=h, rttm_sha256=hashlib.sha256(ref).hexdigest(), speakers=nspk)
            if split=="dev" and nspk>8:
                excluded[sid]=dict(reason="More than eight annotated speakers in the training recording", speakers=nspk, fold=fold)
                continue
            recording=dict(recording="mono", channels=1, audio_paths=[str(target)], duration=info.duration)
            data.append(dict(dataset="voxconverse", session=sid, split=fold, leakage_group="voxconverse:"+sid,
                             uem=[[0.,info.duration]], utterances=turns, recordings=[recording]))
    return data, dict(url=url, archive_sha256=digest(path), published_md5=MD5[split], files=sources, exclusions=excluded)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path); p.add_argument("receipt",type=Path); args=p.parse_args()
    root=args.directory
    root.mkdir(parents=True,exist_ok=True)
    url=f"https://codeload.github.com/joonson/voxconverse/zip/{COMMIT}"
    r=requests.get(url,timeout=60); r.raise_for_status()
    labels=root/"annotations.zip"; labels.write_bytes(r.content)
    with ZipFile(labels) as z:
        refs={k:{Path(n).stem:z.read(n) for n in z.namelist() if "/"+k+"/" in n and n.endswith(".rttm")} for k in MD5}
    if len(refs["dev"])!=216 or len(refs["test"])!=232 or refs["dev"].keys() & refs["test"].keys():
        raise ValueError("Invalid VoxConverse v0.3 partitions")
    rows=[]; receipts={}
    with ThreadPoolExecutor(2) as pool:
        tasks={k:pool.submit(corpus,k,v,root) for k,v in refs.items()}
        for k,task in tasks.items():
            records,receipts[k]=task.result(); rows.extend(records)
    mf=root/"manifest.jsonl"; write_jsonl(mf,rows)
    report=dict(sources=receipts, annotations_sha256=digest(labels), annotation_commit=COMMIT, manifest_sha256=digest(mf),
                counts=Counter(r["split"] for r in rows), original_partition="All 232 official tests untouched. SHA256(2026/<id>) order for 80:20 of 216 development recordings; published within-dev identities unknown. Exclude >8 speakers from optimization/validation due to output capacity.")
    args.receipt.parent.mkdir(parents=True,exist_ok=True); args.receipt.write_text(json.dumps(report,indent=2)+"\n")
    print(report["counts"],flush=True)


if __name__=="__main__": main()
