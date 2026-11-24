"""Bind all 191 microphone means to publisher LFS hashes or the verified full original medium-room archive."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest, write_jsonl
from scripts.acquire_aishell4_training import REV, SIZES, load_catalog, save
from scripts.prepare_beyond_domains import meeting


def finalize(root, refs_path, repo_path, archive_path):
    refs,repo,archive=[json.loads(p.read_text()) for p in (refs_path,repo_path,archive_path)]
    if (repo["publisher_revision"]!=REV or repo["references_sha256"]!=digest(refs_path) or
            not archive["full_archive_crc_verified"] or archive["bytes"]!=SIZES["train_M"] or
            not refs["references_only"] or list(refs["reference_counts"].values())!=[30,108,53]):
        raise ValueError("Incomplete source validation")
    records=refs["by_recording"]
    original=load_catalog(root)
    medium={sid for sid,r in records.items() if r["partition"]=="train_M"}
    if repo["recordings"].keys()!=records.keys() or set(archive["recordings"])!=medium or len(records)!=191:
        raise ValueError("Incomplete original source rosters")
    rows=[]
    author_count=0
    supplemental=[]
    merged={}
    for sid,metadata in sorted(records.items()):
        part=metadata["partition"]
        release=original.get(f"{part}/wav/{sid}.flac")
        audio=repo["recordings"][sid]
        if release is not None:
            if release["sha256"]!=audio["original_sha256"]:
                raise ValueError(f"Different published recording: {sid}")
            origin="publisher_repository"
            author_count+=1
        else:
            if sid not in medium:
                raise ValueError("No independent original source")
            supplemental.append(sid)
            origin="original_medium_archive"
        if sid in medium and audio["original_sha256"]!=archive["recordings"][sid]["original_sha256"]:
            raise ValueError(f"Source cross-check failed at {sid}")
        path=root/part
        d=meeting("aishell4",sid,path/(sid+".flac"),audio["mono_sha256"],path/(sid+".rttm"),metadata["reference"]["sha256"])
        if round(d["recordings"][0]["duration"]*16000)!=audio["frames"]:
            raise ValueError(f"Changed sample count: {sid}")
        d["split"]="train"
        rows.append(d)
        merged[sid]=dict(**metadata,audio=audio,origin=origin)
    if author_count!=183 or sorted(supplemental)!=repo["remaining_archive_confirmation"]:
        raise ValueError("Unresolved source identity in combined release")
    manifest=root/"train.jsonl"
    write_jsonl(manifest,rows)
    return dict(**{k:v for k,v in refs.items() if k not in ("references_only","by_recording","partitions")},
                references_only=False,verification_method="publisher_individual_and_original_medium_archive",
                original_medium_sha256=archive["archive_sha256"],original_medium_bytes=archive["bytes"],
                original_medium_crc_verified=True,official_repository_audio=author_count,
                confirmed_from_original_archive=supplemental,by_recording=merged,
                source_receipts_sha256=[digest(p) for p in (refs_path,repo_path,archive_path)],
                training_manifest_sha256=digest(manifest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","references","individual","medium","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    r=finalize(a.root,a.references,a.individual,a.medium)
    save(a.output,r)
    print(r["registered_train"],r["official_repository_audio"],len(r["confirmed_from_original_archive"]))
