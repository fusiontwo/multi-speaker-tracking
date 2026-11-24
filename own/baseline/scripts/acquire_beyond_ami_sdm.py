"""Restore the distinct array-1 microphone recordings for AMI-SDM training and validation."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import requests

from evaluation.io import digest, write_jsonl
from scripts.acquire_aishell4_test import acquire
from scripts.acquire_aishell4_training import save
from scripts.acquire_ami_headset_mix import REPO, REVISION
from scripts.prepare_beyond_domains import meeting
from scripts.prepare_beyond_joint_domains import REV, source
from scripts.prepare_dover_original_ami import train_audio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("git_repo", "root", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    api = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
                       params={"blobs": "true"}, timeout=30)
    api.raise_for_status()
    release = api.json()
    if release["sha"] != REVISION:
        raise ValueError("Unexpected public audio revision")
    roster = {split: set(source(a.git_repo, f"lists/{split}.meetings.txt").decode().split())
              for split in ("train", "dev", "test")}
    a.root.mkdir(parents=True, exist_ok=True)
    result = dict(repository=REPO, revision=REVISION, annotation_revision=REV, splits={}, shards={})
    for subset, published_split, target, parts in [("dev","validation",18,3), ("train","train",134,19)]:
        folder = a.root/subset
        folder.mkdir(exist_ok=True)
        shards = sorted((s for s in release["siblings"] if s["rfilename"].startswith("sdm/"+published_split+"-")),
                        key=lambda item:item["rfilename"])
        if len(shards) != parts:
            raise ValueError(f"Unexpected SDM shards for {subset}")
        recordings = {}
        rows = []
        for shard in shards:
            relative = shard["rfilename"]
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{relative}"
            progress = folder/(Path(relative).stem+".receipt.json")
            if not progress.exists():
                with TemporaryDirectory(dir=folder) as tmp:
                    scratch = Path(tmp)
                    acquire(shard,scratch,repo=REPO,revision=REVISION)
                    members = {}
                    for batch in pq.ParquetFile(scratch/relative).iter_batches(columns=["audio"],batch_size=1):
                        audio = batch.to_pylist()[0]["audio"]
                        name = Path(audio["path"]).name
                        sid = name.split(".")[0]
                        if name != sid+".Array1-01.wav" or sid in members or sid not in roster[subset]:
                            raise ValueError(f"Unexpected native array microphone or split: {name}")
                        raw = audio["bytes"]
                        identity = hashlib.sha256(raw).hexdigest()
                        row = train_audio(sid,folder,url=url+"#"+name,expected_sha=identity,
                                          download=lambda _,path:path.write_bytes(raw))
                        if row["source_samples_different_from_first_channel"] != 0:
                            raise ValueError(f"Different signals in a single-microphone WAV container: {sid}")
                        members[sid] = row
                    save(progress,dict(shard_sha256=shard["lfs"]["sha256"],members=members))
            proof = json.loads(progress.read_text())
            if proof["shard_sha256"] != shard["lfs"]["sha256"] or recordings.keys() & proof["members"].keys():
                raise ValueError("Different or repeated SDM audio")
            for sid,row in proof["members"].items():
                if sid not in roster[subset] or sid in roster["test"] or digest(folder/(sid+".flac")) != row["flac_sha256"]:
                    raise ValueError(f"Unexpected, changed or held-out meeting {sid}")
                ref, uem = folder/(sid+".rttm"), folder/(sid+".uem")
                for path, prefix in [(ref,"only_words/rttms"), (uem,"uems")]:
                    path.write_bytes(source(a.git_repo,f"{prefix}/{subset}/{path.name}"))
                example = meeting("ami-sdm",sid,folder/(sid+".flac"),row["flac_sha256"],ref,digest(ref),uem)
                example["split"] = subset
                rows.append(example)
            recordings.update(proof["members"])
            result["shards"][relative] = dict(sha256=proof["shard_sha256"],recordings=len(proof["members"]))
            print(subset, len(recordings), flush=True)
        if len(recordings) != target:
            raise ValueError(f"Incomplete pinned SDM partition: {subset}")
        manifest = folder/"meetings.jsonl"
        write_jsonl(manifest,sorted(rows,key=lambda row:row["session"]))
        result["splits"][subset] = dict(recordings=recordings,manifest_sha256=digest(manifest),
                                        absent_from_sdm_snapshot=sorted(roster[subset]-recordings.keys()))
        save(a.output.with_name(a.output.stem+"_"+subset+".json"),result["splits"][subset])
    save(a.output,result)


if __name__ == "__main__":
    main()
