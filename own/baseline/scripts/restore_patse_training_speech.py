"""Restore the frozen PATSE speech inputs from OpenSLR and verify the train/dev/test speaker assignments."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from common.file_hash import sha256_file
from evaluation.http_range_stream import RangeStream
from scripts.acquire_librispeech460_local import HashingReader
from scripts.replay_patse_corpus import DATA, corpus

ROOT = Path("data_external/spatialnet_original")
PLAN = Path("data_external/patse_simulation/scenes.jsonl")
ARCHIVE = "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"


def register(snapshot):
    official, meetings = corpus(snapshot)
    labels = {"train": set(), "dev": set(), "test": set()}
    clean = {}
    for targets in meetings.values():
        for row in targets:
            speakers = dict(re.findall(r"(spk\d+)-(\d+)", row["session_key"]))
            labels["test"].add(speakers[row["speaker_id"]])
            clean[row["clean_path"]] = official[row["clean_path"]]["sha256"]
    if len(clean) != 285 or any(sha256_file(DATA/name) != sha for name,sha in clean.items()):
        raise ValueError("Official test sources changed")
    archive_index = ROOT/"librispeech_100_files.jsonl"
    index = {r["path"]:r for line in archive_index.open() if (r:=json.loads(line))["path"].endswith(".flac")}
    tree = ROOT/"librispeech_inventory.json"
    roles = {r["id"]:r["role"] for r in json.loads(tree.read_text())["rows"] if r["subset"]=="train-clean-100"}
    plan_receipt = json.loads(PLAN.with_name("plan.json").read_text())
    if sha256_file(PLAN) != plan_receipt["plan_sha256"]:
        raise ValueError("Changed registered room schedule")
    items = {}
    scenes = Counter()
    for line in PLAN.open():
        scene = json.loads(line)
        split = scene["split"]
        scenes[split] += 1
        for person in scene["speakers"]:
            labels[split].add(person["speaker"])
            for event in person["events"]:
                p = Path(event["path"])
                identifier = p.stem
                expected = index[str(p)]
                if (identifier.split("-")[0] != person["speaker"] or p.parent.parent.name != person["speaker"]
                        or event["sha256"] != expected["sha256"]):
                    raise ValueError(f"Registered person or original member differs: {p}")
                item = dict(split=split, path=str(p), cache=str(ROOT/"audio_cache"/roles[identifier]/p.name),
                            sha256=expected["sha256"], bytes=expected["bytes"])
                if items.setdefault(str(p.relative_to(ROOT)),item) != item:
                    raise ValueError(f"Repeated utterance has inconsistent supervision: {p}")
    if scenes != {"train":3000,"dev":360} or len(items)!=20024:
        raise ValueError("Incomplete PATSE train/dev plan")
    train_sha = {v["sha256"] for v in items.values() if v["split"]=="train"}
    dev_sha = {v["sha256"] for v in items.values() if v["split"]=="dev"}
    if (train_sha & dev_sha or labels["train"] & labels["dev"] or labels["test"] & (labels["train"]|labels["dev"])
            or labels["test"]!=set(plan_receipt["excluded_replay_speakers"])):
        raise ValueError("Overlapping source identities across registered splits")
    proof=dict(original_snapshot_sha256=sha256_file(snapshot), plan_sha256=sha256_file(PLAN),
               original_member_inventory_sha256=sha256_file(archive_index), cache_role_inventory_sha256=sha256_file(tree),
               scenes=scenes, speakers={k:sorted(v,key=int) for k,v in labels.items()}, original_test_clean_sources=clean,
               source_counts=dict(Counter(r["split"] for r in items.values())), source_bytes=sum(r["bytes"] for r in items.values()),
               train_dev_common_speech_hashes=0, cross_split_speaker_ids=0,
               scope="Registered local PATSE speech selection and all original LibriReplay clean targets. TIGER pretraining membership and voice identity outside published speaker IDs remain unknown.")
    return items,proof


def durable(path, sha):
    if path.is_file() and sha256_file(path) != sha:
        raise ValueError(f"Existing audio differs: {path}")
    volatile = path.is_symlink() and path.resolve().is_relative_to("/dev/shm")
    if path.is_symlink() and not path.exists() and not volatile:
        raise ValueError(f"Unexpected missing link target: {path}")
    return path.is_file() and not volatile


def install(path, raw, sha, link=None):
    if durable(path,sha):
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".patse-source-", delete=False) as tmp:
        staged = Path(tmp.name)
        if link is None:
            tmp.write(raw)
    try:
        if link is not None:
            staged.unlink()
            staged.symlink_to(os.path.relpath(link,path.parent))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def restore(items, proof, url):
    visited = set()
    prior = sum(Path(v["cache"]).is_file() for v in items.values())
    with RangeStream(url,connections=8) as stream:
        reader = HashingReader(stream)
        with tarfile.open(fileobj=reader,mode="r|gz",bufsize=1024**2) as tar:
            for member in tar:
                if member.name not in items:
                    continue
                entry = items[member.name]
                if member.name in visited or not member.isfile() or member.size!=entry["bytes"]:
                    raise ValueError(f"Wrong original member: {member.name}")
                raw = tar.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Original OpenSLR FLAC differs from registered training source: {member.name}")
                path = Path(entry["path"])
                install(path,raw,entry["sha256"])
                install(Path(entry["cache"]),raw,entry["sha256"],link=path)
                visited.add(member.name)
                if len(visited)%1000==0:
                    print("verified",len(visited),reader.bytes,flush=True)
        while reader.read(1024**2):
            pass
    if (visited!=set(items) or reader.bytes!=6387309499 or reader.sha.hexdigest()!=ARCHIVE
            or reader.md5.hexdigest()!="2a93770f6d5c6c964bc36631d331a522"):
        raise ValueError("Original compressed archive or complete selected source population differs")
    for entry in items.values():
        if not durable(Path(entry["path"]),entry["sha256"]) or not durable(Path(entry["cache"]),entry["sha256"]):
            raise ValueError(f"Restored speech is unavailable to the original loader: {entry['path']}")
    proof.update(cache_entries_before=prior, verified_cache_entries=len(items), archive_url=url, archive_bytes=reader.bytes,
                 archive_sha256=reader.sha.hexdigest(), archive_md5=reader.md5.hexdigest())
    return proof


def check_offline_loader(items, receipt):
    from experiments.patse_recovered_training import SceneAudio

    loader = SceneAudio()
    if loader.audio.read_counts["verified_local"]:
        raise ValueError("Expected a cold source loader")
    with (patch.object(loader.audio,"viewer",side_effect=AssertionError("Network fallback reached")),
          patch.object(loader.audio,"parquet",side_effect=AssertionError("Remote parquet reached"))):
        for entry in items.values():
            index = loader.indices[Path(entry["path"]).stem]
            raw = loader.audio.fetch(index)
            if len(raw)!=entry["bytes"] or hashlib.sha256(raw).hexdigest()!=entry["sha256"]:
                raise ValueError(f"Native input changed: {entry['path']}")
    counts = loader.audio.read_counts
    if counts["verified_local"]!=len(items) or sum(counts.values())!=len(items):
        raise ValueError(f"Unexpected native source counts: {counts}")
    receipt["native_loader_reads"] = counts
    return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("output",type=Path)
    operation=parser.add_mutually_exclusive_group()
    operation.add_argument("--archive-url",help="Stream the original train-clean-100.tar.gz from an OpenSLR mirror")
    operation.add_argument("--offline-loader",action="store_true",help="Read every selected utterance with the native source loader")
    a=parser.parse_args()
    sources,report=register(a.snapshot)
    if a.archive_url:
        with (ROOT/".patse-training-speech.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            report=restore(sources,report,a.archive_url)
    elif a.offline_loader:
        report=check_offline_loader(sources,report)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
