"""Bind all 191 microphone means to publisher files or verified original medium-room recordings."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest, write_jsonl
from scripts.acquire_aishell4_training import REV, SIZES, load_catalog, save
from scripts.acquire_aishell4_individual import OPENSLR
from scripts.prepare_beyond_domains import meeting


def verify_native(headers, other_headers, decoded, recordings, missing):
    urls = {OPENSLR[host] + "/train_M.tar.gz" for host in ("trmal", "magicdata")}
    if (len(missing) != 8 or {headers["url"], other_headers["url"]} != urls
            or headers["catalog_sha256"] != other_headers["catalog_sha256"]
            or headers["catalog_sha256"] != decoded["catalog_sha256"]
            or headers["archive_bytes"] != other_headers["archive_bytes"] or headers["archive_bytes"] != SIZES["train_M"]
            or headers["recordings"] != other_headers["recordings"]
            or set(headers["recordings"]) != missing or set(decoded["recordings"]) != missing):
        raise ValueError("Original archive windows or decoded roster disagree")
    for sid in sorted(missing):
        header, pcm, audio = headers["recordings"][sid], decoded["recordings"][sid], recordings[sid]
        if (header["name"] != f"train_M/wav/{sid}.flac" or header["flac_streaminfo"] != pcm["flac_streaminfo"]
                or pcm["original_flac_sha256"] != audio["original_sha256"]
                or pcm["mono_file_sha256"] != audio["mono_sha256"] or pcm["mono_pcm_sha256"] != audio["mono_int32le_sha256"]
                or pcm["flac_streaminfo"]["samples"] != audio["frames"]):
            raise ValueError(f"Archive PCM and training input differ at {sid}")


def finalize(root, refs_path, repo_path, archive_path, other_headers=None, native_pcm=None):
    refs,repo,archive=[json.loads(p.read_text()) for p in (refs_path,repo_path,archive_path)]
    if (repo["publisher_revision"]!=REV or repo["references_sha256"]!=digest(refs_path) or
            not refs["references_only"] or list(refs["reference_counts"].values())!=[30,108,53]):
        raise ValueError("Incomplete source validation")
    receipts = [refs_path, repo_path, archive_path]
    if native_pcm:
        receipts.extend([other_headers, native_pcm])
        verify_native(archive, json.loads(other_headers.read_text()), json.loads(native_pcm.read_text()),
                      repo["recordings"], set(repo["remaining_archive_confirmation"]))
        method = "publisher_individual_and_original_pcm"
        archive_identity = dict(original_medium_bytes=archive["archive_bytes"], original_medium_crc_verified=False,
                                verified_original_pcm_count=8, independent_archive_mirrors=2)
    else:
        if not archive["full_archive_crc_verified"] or archive["bytes"] != SIZES["train_M"]:
            raise ValueError("Incomplete original medium archive")
        method = "publisher_individual_and_original_medium_archive"
        archive_identity = dict(original_medium_sha256=archive["archive_sha256"], original_medium_bytes=archive["bytes"],
                                original_medium_crc_verified=True)
    records=refs["by_recording"]
    original=load_catalog(root)
    medium={sid for sid,r in records.items() if r["partition"]=="train_M"}
    if repo["recordings"].keys()!=records.keys() or len(records)!=191 or (not native_pcm and set(archive["recordings"])!=medium):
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
            origin="original_archive_pcm" if native_pcm else "original_medium_archive"
        if not native_pcm and sid in medium and audio["original_sha256"]!=archive["recordings"][sid]["original_sha256"]:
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
    manifest=root/("train_native_pcm.jsonl" if native_pcm else "train.jsonl")
    write_jsonl(manifest,rows)
    return dict(**{k:v for k,v in refs.items() if k not in ("references_only","by_recording","partitions")},
                references_only=False,verification_method=method, **archive_identity,official_repository_audio=author_count,
                confirmed_from_original_archive=supplemental,by_recording=merged,
                source_receipts_sha256=[digest(p) for p in receipts],
                training_manifest_sha256=digest(manifest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","references","individual","medium","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--other-headers", type=Path)
    p.add_argument("--native-pcm", type=Path)
    a=p.parse_args()
    if bool(a.other_headers) != bool(a.native_pcm):
        p.error("Supply both --other-headers and --native-pcm")
    r=finalize(a.root,a.references,a.individual,a.medium,a.other_headers,a.native_pcm)
    save(a.output,r)
    print(r["registered_train"],r["official_repository_audio"],len(r["confirmed_from_original_archive"]))
