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


def aishell_rows(receipt, manifest):
    proof = json.loads(receipt.read_text())
    if proof["references_only"] or proof["registered_train"] != 191 or proof["held_out_test"] != 20:
        raise ValueError("Expected the entire original AISHELL-4 training release")
    method = proof.get("verification_method")
    if method in ("publisher_individual_and_original_medium_archive", "publisher_individual_and_original_pcm"):
        if (proof["original_medium_bytes"] != 25499868580
                or proof["official_repository_audio"] != 183 or len(set(proof["confirmed_from_original_archive"])) != 8):
            raise ValueError("Incomplete coverage by publisher hashes and the original archive")
        if method == "publisher_individual_and_original_medium_archive" and not proof["original_medium_crc_verified"]:
            raise ValueError("Incomplete original medium archive")
        if method == "publisher_individual_and_original_pcm" and (
                proof["verified_original_pcm_count"] != 8 or proof["independent_archive_mirrors"] != 2):
            raise ValueError("Incomplete original medium PCM verification")
    else:
        if method is not None or set(proof["partitions"]) != {"train_L", "train_M", "train_S"}:
            raise ValueError("Missing original training partitions")
        for partition in proof["partitions"].values():
            if not partition["full_archive_crc_verified"] or partition["archive_bytes"] != partition["processed_bytes"]:
                raise ValueError("Incomplete AISHELL-4 archive")
    if digest(manifest) != proof["training_manifest_sha256"]:
        raise ValueError("Incorrect AISHELL-4 training manifest")
    rows = read_jsonl(manifest)
    if len(rows) != 191 or {row["session"] for row in rows} != set(proof["by_recording"]):
        raise ValueError("Incorrect AISHELL-4 training roster")
    for row in rows:
        sid = row["session"]
        original = proof["by_recording"][sid]
        entry, = row["recordings"]
        audio, = entry["audio_paths"]
        if (row["split"] != "train" or row["dataset"] != "aishell4" or entry["channels"] != 1
                or digest(audio) != original["audio"]["mono_sha256"]):
            raise ValueError(f"Changed AISHELL-4 training waveform: {sid}")
    return rows


def prepare(repo, out, ramc=None, ramc_receipt=None, aishell=None, aishell_receipt=None,
            sdm=None, sdm_receipt=None, ali=None, ali_receipts=None):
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
    if aishell is not None:
        rows.extend(aishell_rows(aishell_receipt, aishell))
        from evaluation.rebuild.benchmark import registered_ids
        test_groups.update("aishell4:"+sid for sid in registered_ids("aishell4"))
        transport["aishell4_training_receipt_sha256"] = digest(aishell_receipt)
    if sdm is not None:
        from scripts.acquire_ami_headset_mix import REVISION as audio_revision
        restored = json.loads(sdm_receipt.read_text())
        if restored["revision"] != audio_revision or restored["annotation_revision"] != REV:
            raise ValueError("Different AMI SDM source revision")
        for split, count in (("train",134), ("dev",18)):
            manifest_path = sdm / split / "meetings.jsonl"
            evidence = restored["splits"][split]
            same_sessions = {sid for sid, row in records.items() if row["split"] == split}
            sdm_rows = read_jsonl(manifest_path)
            if (digest(manifest_path) != evidence["manifest_sha256"] or len(sdm_rows) != count
                    or set(evidence["recordings"]) != {r["session"] for r in sdm_rows}
                    or set(evidence["absent_from_sdm_snapshot"]) != ({"IS1003b","IS1007d"} if split == "train" else set())
                    or set(evidence["recordings"]) != same_sessions-set(evidence["absent_from_sdm_snapshot"])):
                raise ValueError(f"Different AMI SDM and headset physical-session split: {split}")
            for r in sdm_rows:
                sid = r["session"]
                mic, = r["recordings"]
                path, = mic["audio_paths"]
                if (mic["channels"] != 1 or r["dataset"] != "ami-sdm" or r["split"] != split
                        or digest(path) != evidence["recordings"][sid]["flac_sha256"]):
                    raise ValueError(f"Different AMI SDM waveform at {sid}")
            rows.extend(sdm_rows)
        test_groups.update("ami-sdm:"+sid for sid in held)
        transport["ami_sdm_training_receipt_sha256"] = digest(sdm_receipt)
    if ali is not None:
        from scripts.acquire_alimeeting_train_dev import validated_partition
        ali_held = None
        for split, receipt in zip(("train", "dev"), ali_receipts, strict=True):
            restored, held_ali = validated_partition(split, ali / split / "meetings.jsonl", receipt)
            if ali_held is not None and ali_held != held_ali:
                raise ValueError("Different AliMeeting test population between acquisition receipts")
            ali_held = held_ali
            rows.extend(restored)
            transport[f"alimeeting_{split}_receipt_sha256"] = digest(receipt)
        test_groups.update("alimeeting-far:" + sid for sid in ali_held)
    by_split={k:{r["leakage_group"] for r in rows if r["split"]==k} for k in ("train","dev")}
    paths={k:{str(Path(p).resolve()) for r in rows if r["split"]==k for wave in r["recordings"] for p in wave["audio_paths"]} for k in by_split}
    if (by_split["train"] & by_split["dev"] or paths["train"] & paths["dev"] or
            test_groups.intersection(by_split["train"]|by_split["dev"]) or sum(map(len,by_split.values()))!=len(rows)):
        raise ValueError("Shared recording ID or waveform between partitions")
    hist=Counter((r["dataset"],r["split"]) for r in rows)
    manifest=out/"train_dev.jsonl"
    write_jsonl(manifest,rows)
    domains = "Only AMI headset mix and VoxConverse" if ramc is None else "AMI headset mix, VoxConverse and MagicData-RAMC"
    if aishell is not None:
        domains += ", plus the original AISHELL-4 training split"
    if sdm is not None:
        domains += ", plus the pinned 134/18 AMI SDM snapshot"
    if ali is not None:
        domains += ", plus the organizer AliMeeting far-field Train and Eval audio and TextGrids"
    return dict(ami_reference_revision=REV,ami_files=records,vox_manifest_sha256=digest(vox_manifest),
                combined_sha256=digest(manifest),counts={f"{k}/{s}":v for (k,s),v in hist.items()},
                extra_training_audio_excluded=sorted(set(waves)-set(source(repo,"lists/train.meetings.txt").decode().split())),
                training_dev_recording_intersection=0,train_dev_wave_path_intersection=0,test_recording_intersection=0,
                **transport, scope=domains +
                    " of the paper's aggregated fine-tuning domains. Reference-label choice and Vox 80/20 draw are local. No test examples selected.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("directory",type=Path)
    p.add_argument("--ramc",type=Path,help="Verified RAMC lossless train/dev manifests")
    p.add_argument("--ramc-receipt",type=Path,help="Original full-archive extraction and partition receipt")
    p.add_argument("--aishell", type=Path, help="All 191 losslessly downmixed original training recordings")
    p.add_argument("--aishell-receipt", type=Path, help="Full-archive CRC and per-recording identity receipt")
    p.add_argument("--ami-sdm", type=Path, help="Restored SDM training and validation split directory")
    p.add_argument("--ami-sdm-receipt", type=Path)
    p.add_argument("--ali", type=Path, help="Verified AliMeeting train and dev partition directory")
    p.add_argument("--ali-receipts", type=Path, nargs=2, metavar=("TRAIN", "DEV"))
    a=p.parse_args()
    if bool(a.aishell) != bool(a.aishell_receipt):
        p.error("Supply both --aishell and --aishell-receipt")
    if bool(a.ramc)!=bool(a.ramc_receipt):
        p.error("Supply both --ramc and --ramc-receipt")
    if bool(a.ami_sdm)!=bool(a.ami_sdm_receipt):
        p.error("Supply both --ami-sdm and --ami-sdm-receipt")
    if bool(a.ali) != bool(a.ali_receipts):
        p.error("Supply both --ali and --ali-receipts")
    result=prepare(a.source,a.directory,a.ramc,a.ramc_receipt,a.aishell,a.aishell_receipt,a.ami_sdm,a.ami_sdm_receipt,
                   a.ali,a.ali_receipts)
    (a.directory/"cohort.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["counts"],result["extra_training_audio_excluded"])
