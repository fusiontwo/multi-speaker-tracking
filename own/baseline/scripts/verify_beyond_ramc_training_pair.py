"""Replay frame supervision for both completed RAMC training arms and compare like-for-like validation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from baselines.beyond_der.data import targets
from common.file_hash import sha256_file
from evaluation.io import read_jsonl
from scripts.score_beyond_joint_dev import score


def tensor_sha(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def compare(proof, before, after):
    reg = json.loads((proof/"beyond_joint_three_participants/supervision.json").read_text())
    manifests = [proof/"beyond_ami_vox_ramc/train_dev.jsonl", proof/"beyond_joint_three_participants/train_dev.jsonl"]
    if [sha256_file(m) for m in manifests] != [reg["source_manifest_sha256"],reg["manifest_sha256"]]:
        raise ValueError("Different pre- or post-correction manifest")
    partitions = [read_jsonl(p) for p in manifests]
    evidence = [json.loads((d/"feature_evidence.json").read_text()) for d in (before,after)]
    meta = [json.loads((d/"provenance.json").read_text()) for d in (before,after)]
    if (len(partitions[0]) != 658 or {k for k in meta[0] if meta[0][k] != meta[1][k]} != {"manifest_sha256","source_sha256"}
            or meta[0]["seed"] != 2026 or meta[0]["original_pretraining_completed"]):
        raise ValueError("Different acoustic roster, initialization or optimization protocol")
    edits = {Path(k).name for k in meta[0]["source_sha256"] if meta[0]["source_sha256"][k]!=meta[1]["source_sha256"][k]}
    if edits != {"data.py"} or [m["manifest_sha256"] for m in meta] != [sha256_file(m) for m in manifests]:
        raise ValueError("Unexpected code or manifest changes in paired training")
    lookup = [{(r["dataset"],r["session"]):r for r in part} for part in partitions]
    if lookup[0].keys()!=lookup[1].keys() or len(lookup[0])!=658:
        raise ValueError("Unexpected duplicate or changed identity")
    by_split = Counter()
    affected = Counter()
    rows = {}
    for a,b in zip(*evidence,strict=True):
        key = (a["dataset"],a["session"])
        old, new = (m[key] for m in lookup)
        if (any(a[k]!=b[k] for k in ("dataset","session","split","recording","start","end","frames","feature_sha256"))
                or any(old[k]!=new[k] for k in old if k!="utterances") or a["split"] not in ("train","dev")
                or key in rows):
            raise ValueError(f"Mismatch in source, split or recorded features: {key}")
        original, ids = targets(old["utterances"], a["frames"], a["start"])
        if ids!=a["speakers"] or tensor_sha(original)!=a["labels_sha256"]:
            raise ValueError(f"Previous frame labels could not be reproduced: {key}")
        keep = [i for i,name in enumerate(ids) if not (old["dataset"]=="magicdata-ramc" and name==reg["removed_label"])]
        expected = original[:,keep]
        recomputed, people = targets(new["utterances"],b["frames"],b["start"])
        if (people != [ids[i] for i in keep] or people!=b["speakers"] or not torch.equal(expected,recomputed)
                or tensor_sha(expected)!=b["labels_sha256"]):
            raise ValueError(f"New supervision changed outside the registered event column: {key}")
        split=f'{a["dataset"]}/{a["split"]}'
        changed=a["labels_sha256"]!=b["labels_sha256"]
        by_split[split]+=1
        affected[split]+=int(changed)
        rows[key]=dict(frames=a["frames"], acoustic_sha256=a["feature_sha256"],
                       before_labels=a["labels_sha256"],after_labels=b["labels_sha256"])
    if rows.keys()!=lookup[0].keys():
        raise ValueError("Incomplete training evidence")
    dev = [score(d,True,1) for d in (before,after)]
    if any(r["updates"]!=73 or r["all_domains"]["recordings"]!=78 for r in dev):
        raise ValueError("Incomplete optimizer or validation run")
    # The RAMC references changed. AMI and VoxConverse retain identical supervised time.
    paired={}
    for domain in ("ami-mix","voxconverse"):
        v=[r["by_corpus"][domain] for r in dev]
        if abs(v[0]["seconds"]["reference_speaker_seconds"]-v[1]["seconds"]["reference_speaker_seconds"])>1e-6:
            raise ValueError("Different scored reference time")
        paired[domain]=dict(before=v[0],after=v[1])
    return dict(checkpoint_sha256=[r["files_sha256"]["epoch_001.pt"] for r in dev],seed=2026,updates=[r["updates"] for r in dev],
                counts=[r["all_domains"]["estimated_counts"] for r in dev],initialization_sha256=meta[0]["initialization_sha256"],
                label=reg["removed_label"],sessions_by_split=by_split,changed_labels=affected,paired_validation=paired,
                RAMC_after_participants_only=dev[1]["by_corpus"]["magicdata-ramc"],
                validation_sha256=[r["files_sha256"]["validation_001.json"] for r in dev],
                frames=sum(a["frames"] for a in rows.values()),recordings={"/".join(k):v for k,v in rows.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("proof","before","after","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    r=compare(a.proof,a.before,a.after)
    with a.output.open("x") as f:
        json.dump(r,f,indent=2)
        f.write("\n")
    print(len(r["recordings"]),r["frames"],r["changed_labels"],r["counts"])
