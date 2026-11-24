"""Register the original train/dev audio for the available Beyond DER fine-tuning domains."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from evaluation.io import digest, read_jsonl, write_jsonl
from scripts.prepare_beyond_domains import meeting

REV = "2509d8933721023fab4def2618aabd5c28eb82e9"


def source(repo, name):
    return subprocess.check_output(["git","-C",str(repo),"show",REV+":"+name])


def prepare(repo, out, ramc=None, ramc_receipt=None):
    out.mkdir(parents=True,exist_ok=True)
    train = json.loads(Path("results/audit_16/confirm_20261125/dover_original_ami/audio_mirror.json").read_text())
    waves = {r["session"]:r for r in train["files"]}
    dev = json.loads(Path("results/audit_16/web/ls_ami_development.json").read_text())
    if dev["reference_revision"] != REV:
        raise ValueError("Different official AMI reference")
    held = set(source(repo,"lists/test.meetings.txt").decode().split())
    if len(held)!=16:
        raise ValueError("Different AMI test roster")
    rows, records = [], {}
    for split,num in (("train",136),("dev",18)):
        groups=source(repo,f"lists/{split}.meetings.txt").decode().split()
        if len(set(groups))!=len(groups) or len(groups)!=num or held.intersection(groups):
            raise ValueError("Unexpected or leaking AMI split")
        for sid in groups:
            folder=out/"ami-reference"/split
            folder.mkdir(parents=True,exist_ok=True)
            ref,uem=folder/(sid+".rttm"),folder/(sid+".uem")
            for path,prefix in ((ref,"only_words/rttms"),(uem,"uems")):
                data=source(repo,f"{prefix}/{split}/{path.name}")
                if path.exists() and path.read_bytes()!=data:
                    raise ValueError("Annotation bytes changed")
                path.write_bytes(data)
            if split=="train":
                wav=Path("data_external/dover_ami_training/train_audio_mirror")/(sid+".flac")
                audio=waves[sid]
            else:
                audio=dev["audio"][sid]
                wav=Path(audio["path"])
            row=meeting("ami-mix",sid,wav,audio["flac_sha256"],ref,digest(ref),uem)
            row["split"]=split
            rows.append(row)
            records[sid]=dict(split=split,original_wave_sha256=audio["wav_sha256"],flac_sha256=audio["flac_sha256"],
                              rttm_sha256=digest(ref),uem_sha256=digest(uem))
    vox_manifest=Path("data_external/beyond_voxconverse/manifest.jsonl")
    vox=read_jsonl(vox_manifest)
    if Counter(s["split"] for s in vox)!={"train":155,"dev":41,"test":232}:
        raise ValueError("Different original VoxConverse partitions")
    rows.extend(s for s in vox if s["split"] in ("train","dev"))
    test_groups={s["leakage_group"] for s in vox if s["split"]=="test"}|{f"ami-mix:{s}" for s in held}
    transport = {}
    if ramc is not None:
        identity = json.loads(ramc_receipt.read_text())
        transport = {"ramc_original_receipt_sha256":digest(ramc_receipt)}
        registered = identity["splits"]
        if [len(registered[k]) for k in ("train","dev","test")] != [289,19,43]:
            raise ValueError("Incomplete publisher RAMC partitions")
        for subset in ("train","dev"):
            part = ramc / (subset+".jsonl")
            records_ramc = read_jsonl(part)
            if (digest(part)!=identity["partition_sha256"][subset]["manifest"]
                    or [r["session"] for r in records_ramc]!=registered[subset]):
                raise ValueError(f"Changed original RAMC {subset} manifest")
            for r in records_ramc:
                wav, = r["recordings"]
                path, = wav["audio_paths"]
                original = identity["train_dev_originals"][r["session"]]
                if (r["dataset"]!="magicdata-ramc" or r["split"]!=subset
                        or original["path"]!=path or digest(path)!=original["sha256"]):
                    raise ValueError(f"Incorrect RAMC input: {r['session']}")
            rows.extend(records_ramc)
        test_groups.update("magicdata-ramc:"+sid for sid in registered["test"])
    by_split={k:{r["leakage_group"] for r in rows if r["split"]==k} for k in ("train","dev")}
    paths={k:{str(Path(p).resolve()) for r in rows if r["split"]==k for wave in r["recordings"] for p in wave["audio_paths"]} for k in by_split}
    if (by_split["train"] & by_split["dev"] or paths["train"] & paths["dev"] or
            test_groups.intersection(by_split["train"]|by_split["dev"]) or sum(map(len,by_split.values()))!=len(rows)):
        raise ValueError("Shared recording ID or waveform between partitions")
    hist=Counter((r["dataset"],r["split"]) for r in rows)
    manifest=out/"train_dev.jsonl"
    write_jsonl(manifest,rows)
    return dict(ami_reference_revision=REV,ami_files=records,vox_manifest_sha256=digest(vox_manifest),
                combined_sha256=digest(manifest),counts={f"{k}/{s}":v for (k,s),v in hist.items()},
                extra_training_audio_excluded=sorted(set(waves)-set(source(repo,"lists/train.meetings.txt").decode().split())),
                training_dev_recording_intersection=0,train_dev_wave_path_intersection=0,test_recording_intersection=0,
                **transport, scope=("Only AMI headset mix and VoxConverse" if ramc is None else
                                    "AMI headset mix, VoxConverse and MagicData-RAMC") +
                    " of the paper's aggregated fine-tuning domains. Reference-label choice and Vox 80/20 draw are local. No test examples selected.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("directory",type=Path)
    p.add_argument("--ramc",type=Path,help="Verified RAMC lossless train/dev manifests")
    p.add_argument("--ramc-receipt",type=Path,help="Original full-archive extraction and partition receipt")
    a=p.parse_args()
    if bool(a.ramc)!=bool(a.ramc_receipt):
        p.error("Supply both --ramc and --ramc-receipt")
    result=prepare(a.source,a.directory,a.ramc,a.ramc_receipt)
    (a.directory/"cohort.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["counts"],result["extra_training_audio_excluded"])
