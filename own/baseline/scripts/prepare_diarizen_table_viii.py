"""Recover the single-channel evaluation inputs and references specified by DiariZen Table VIII."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import soundfile as sf

from evaluation.io import digest, read_jsonl
from scripts.acquire_aishell4_training import mix

CONTRACT = Path("docs/reproduction/diarizen_table_viii.json")
DIR = Path("results/audit_16/confirm_20261125")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    if path.is_file() and path.read_bytes() != data:
        raise ValueError(f"Different previously registered evidence at {path}")
    path.write_bytes(data)


def native_reference(repo, name, rev):
    prefix = "recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/"+name+"/"
    return {key:subprocess.check_output(["git","-C",str(repo),"show",rev+":"+prefix+key])
            for key in ("wav.scp","rttm","all.uem")}


def prepare(name, repo, work, out):
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    spec = read(CONTRACT)
    waves = {}
    source = {}
    if name in ("AliMeeting","AISHELL4"):
        material = native_reference(repo,name,spec["authors_reference_revision"])
        expected = {r.split()[0] for r in material["wav.scp"].decode().splitlines()}
        if len(expected)!=20:
            raise ValueError("Incomplete author test set")
        if name == "AliMeeting":
            release = Path("results/audit_16/web/alimeeting_test.json")
            for member, item in read(release)["audio"].items():
                if "/Test_Ali_far/" in member:
                    if (item["channels"],item["kept_channel"])!=(8,0):
                        raise ValueError(f"Wrong original microphone {member}")
                    path = Path(item["path"])
                    waves[path.stem] = (path,item["flac_sha256"])
        else:
            original = Path("data_external/aishell4")
            release = original/"receipt.json"
            checked = read(DIR/"aishell4_downmix.json")
            if checked["official_test_receipt_sha256"]!=digest(release) or checked["frames_with_different_downmix"]!=0:
                raise ValueError("Incomplete independent microphone comparison")
            for item in read(release)["files"]:
                if not item["file"].startswith("test/wav/"):
                    continue
                path = original/item["file"]
                with path.open("rb") as stream:
                    restored = mix(SimpleNamespace(name=path.name,size=path.stat().st_size),stream,work,item)
                if restored["mono_int32le_sha256"] != checked["meetings"][path.stem]["mono_int32le_sha256"]:
                    raise ValueError(f"Incorrect physical sample mean at {path}")
                waves[path.stem] = (work/path.name,restored["mono_sha256"])
        source = dict(repository=spec["authors_reference_revision"], dataset_receipt=digest(release))
    elif name=="RAMC":
        release=DIR/"ramc_test_transport.json"
        dataset=read(release)
        if not dataset["full_test"]:
            raise ValueError("Incomplete RAMC corpus")
        waves={sid:(Path(item["path"]),item["sha256"]) for sid,item in dataset["test_originals"].items()}
        ref=Path("data_external/magicdata_ramc/test_transport/paper_test/rttm_gt_test")
        full=read(DIR/"ramc_all_partitions.json")
        original_reference=full["test_rttm_sha256"]
        if digest(ref)!=original_reference:
            raise ValueError("Changed RAMC reference")
        expected=set(full["splits"]["test"])
        material={"rttm":ref.read_bytes()}
        source=dict(dataset_receipt=digest(release), reference="Original corpus converter including unattributed events")
    elif name=="NOTSOFAR1":
        release=Path("docs/rebuild/notsofar_sc_inputs.json")
        receipt=read(release)
        manifest=Path("results/rebuild/notsofar_sc_inputs/manifest.json")
        metadata=read_jsonl(manifest)
        expected=set(receipt["records"])
        refs,regions=[],[]
        for r in metadata:
            path=Path(r["audio_filepath"])
            sid=path.stem
            item=receipt["records"][sid]
            ref,region=Path(r["rttm_filepath"]),Path(r["uem_filepath"])
            if sid in waves or digest(ref)!=item["reference_sha256"] or sf.info(path).frames!=item["frames"]:
                raise ValueError("Changed original NOTSOFAR single-channel input")
            waves[sid]=(path,item["audio_sha256"])
            refs.append(ref.read_bytes().rstrip()+b"\n")
            regions.append(region.read_bytes().rstrip()+b"\n")
        if len({v["meeting"] for v in receipt["records"].values()})!=80:
            raise ValueError("Expected 80 meetings recorded on 160 single-channel devices")
        material={"rttm":b"".join(refs),"all.uem":b"".join(regions)}
        source=dict(dataset_receipt=digest(release), manifest_sha256=digest(manifest), reference_source=receipt["mfa_source"])
    elif name=="MSDWild":
        release=DIR/"diarizen_table_viii/msdwild_source.json"
        dataset=read(release)
        expected=set(dataset["recordings"])
        waves={sid:(Path(row["path"]),row["sha256"]) for sid,row in dataset["recordings"].items()}
        path=Path("data_external/msdwild_few_val/few.val.rttm")
        if digest(path)!=dataset["reference_sha256"]["test"] or dataset["split_mapping"]["test"]!="few.val":
            raise ValueError("Different MSDWild reference split")
        material={"rttm":path.read_bytes()}
        source=dict(dataset_receipt=digest(release), reference_revision=dataset["github_revision"], audio_revision=dataset["hf_revision"])
    else:
        release=Path("results/audit_16/web/beyond_voxconverse.json")
        dataset=read(release)
        folder=Path("data_external/beyond_voxconverse")
        archive=folder/"annotations.zip"
        if digest(archive)!=dataset["annotations_sha256"]:
            raise ValueError("Changed original VoxConverse annotation archive")
        expected=set(dataset["sources"]["test"]["files"])
        refs=[]
        with ZipFile(archive) as z:
            for sid,item in sorted(dataset["sources"]["test"]["files"].items()):
                path=folder/"test"/(sid+".wav")
                waves[sid]=(path,item["audio_sha256"])
                raw=z.read("voxconverse-"+dataset["annotation_commit"]+"/test/"+sid+".rttm")
                if hashlib.sha256(raw).hexdigest()!=item["rttm_sha256"]:
                    raise ValueError(f"Changed original annotation for {sid}")
                refs.append(raw.rstrip()+b"\n")
        material={"rttm":b"".join(refs)}
        source=dict(dataset_receipt=digest(release), reference_revision=dataset["annotation_commit"])
    registered={"AliMeeting":20,"AISHELL4":20,"RAMC":43,"VoxConverse":232,"NOTSOFAR1":160,"MSDWild":490}
    if len(waves)!=registered[name] or expected!=waves.keys():
        raise ValueError("Different recording identities")
    rows={}
    for sid,(path,sha) in sorted(waves.items()):
        info=sf.info(path)
        if info.channels!=1 or info.samplerate!=16000 or digest(path)!=sha:
            raise ValueError(f"Unexpected audio for {sid}")
        rows[sid]=dict(path=str(path),sha256=sha,frames=info.frames)
    if "all.uem" not in material:
        material["all.uem"]="".join(f"{sid} 1 0 {r['frames']/16000:.9f}\n" for sid,r in rows.items()).encode()
        source["scoring_region"]="entire original recording"
    for key,col in (("all.uem",0),("rttm",1)):
        if {line.split()[col] for line in material[key].decode().splitlines() if line.strip()}!=expected:
            raise ValueError("Gold, scoring regions and audio must cover the same sessions")
    for key,raw in material.items():
        write(out/key,raw)
    result=dict(dataset=name, sessions=sorted(rows), original=source, recordings=rows,
                contract_sha256=digest(CONTRACT), published_DER_percent=spec["published"][name],
                references={key:digest(out/key) for key in material})
    write(out/"roster.json",(json.dumps(result,indent=2)+"\n").encode())
    print(name,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=("AliMeeting","AISHELL4","RAMC","VoxConverse","NOTSOFAR1","MSDWild"))
    for key in ("repo","work","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    prepare(a.dataset,a.repo,a.work,a.output)
