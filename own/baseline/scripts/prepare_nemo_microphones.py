"""Materialize complete source-checked NeMo AMI-headset and AliMeeting far-field input lists."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import tarfile

import numpy as np
import requests
import soundfile as sf

from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.rebuild.benchmark import registered_ids


def ami(a):
    receipt = {r["session"]:r for r in json.loads(Path("docs/rebuild/ami_ihm.json").read_text())}
    source = {Path(r["audio_filepath"]).stem:r for r in read_jsonl(".runtime/repro16_ami/manifest.json")}
    if set(source)!=set(receipt) or set(source)!=registered_ids("ami"):
        raise ValueError("Incomplete AMI inputs")
    for sid,r in sorted(receipt.items()):
        wav = a.data/(sid+".flac")
        if digest(r["file"])!=r["flac_sha256"]:
            raise ValueError("Prior verified headset copy changed")
        with sf.SoundFile(wav) as fresh, sf.SoundFile(r["file"]) as old:
            if ((fresh.samplerate,fresh.frames,fresh.channels)!=(16000,r["frames"],1)
                    or any(not np.array_equal(x,old.read(len(x),dtype="int16")) for x in fresh.blocks(blocksize=65536,dtype="int16"))):
                raise ValueError("Mismatch in independently downloaded headset audio")
        yield sid, dict(source[sid],audio_filepath=str(wav.absolute()),duration=r["frames"]/16000)


def mix_headsets(out, items, frames):
    tmp = out.with_suffix(".partial")
    with ExitStack() as stack:
        inputs = [stack.enter_context(sf.SoundFile(item["path"])) for item in items]
        if any((s.samplerate,s.channels,s.frames) != (16000,1,item["frames"]) for s,item in zip(inputs,items)):
            raise ValueError("Released headset header differs from acquisition receipt")
        with sf.SoundFile(tmp,"w",format="FLAC",subtype="PCM_16",channels=1,samplerate=16000) as writer:
            for start in range(0,frames,65536):
                n = min(65536, frames - start)
                total = np.zeros(n,dtype=np.int32)
                for stream in inputs:
                    values = stream.read(n,dtype="int16")
                    total[:len(values)] += values
                writer.write(np.rint(total / len(inputs)).astype(np.int16))
    tmp.replace(out)


def near_mixtures(a, release):
    groups = defaultdict(list)
    for name, item in sorted(release["audio"].items()):
        if "/Test_Ali_near/" in name:
            groups[Path(name).stem.split("_N_")[0]].append(item)
    if set(groups) != set(release["references"]) or sum(map(len, groups.values())) != 60:
        raise ValueError("Incomplete AliMeeting near-field headsets")
    for sid, items in sorted(groups.items()):
        if not 2 <= len(items) <= 4 or any(digest(item["path"]) != item["flac_sha256"] for item in items):
            raise ValueError(f"Changed released headsets in {sid}")
        frames = max(item["frames"] for item in items)
        out = a.output / (sid + ".flac")
        mix_headsets(out, items, frames)
        yield sid, out, frames


def nsf_mhm(a):
    from evaluation.rebuild.notsofar_native import MFA_SHA
    from scripts.notsofar_challenge_roster import API, PREFIX, REV
    from scripts.notsofar_close_talk_sources import acquire, ROOT
    from scripts.serial_experiments import save

    archive = Path("data_external/notsofar_mfa/notsofar1-channels_mfa_rttms.tar.gz")
    roster = json.loads(Path("docs/rebuild/notsofar_sc_inputs.json").read_text())
    groups = defaultdict(list)
    for sid, device in sorted(roster["records"].items()):
        groups[device["meeting"]].append((sid, device["frames"]))
    if digest(archive) != MFA_SHA or roster["release_revision"] != REV or len(groups) != 80:
        raise ValueError("Changed challenge or forced-alignment release")
    lineage = {}
    with tarfile.open(archive) as source, ThreadPoolExecutor(3) as pool:
        released = {Path(m.name).stem for m in source if m.isfile() and Path(m.name).parent == Path("eval")}
        if released != set(roster["records"]) or len(released) != 160:
            raise ValueError("Incomplete forced-alignment test set")
        for meeting, devices in sorted(groups.items()):
            if len(devices) != 2 or len({frames for _,frames in devices}) != 1:
                raise ValueError(f"Different recording clocks for {meeting}")
            refs = [source.extractfile(f"eval/{sid}.rttm").read().decode() for sid,_ in devices]
            annotations = []
            for (sid,_), ref in zip(devices, refs):
                rows = [line.split() for line in ref.splitlines() if line.strip()]
                if not rows or any(r[1] != sid for r in rows):
                    raise ValueError(f"Wrong reference ID for {sid}")
                annotations.append([r[:1] + r[2:] for r in rows])
            if annotations[0] != annotations[1]:
                raise ValueError(f"Device-specific timing differs for {meeting}")
            sid, frames = devices[0]
            remote = requests.get(f"{API}/{meeting}/close_talk", timeout=45)
            remote.raise_for_status()
            entries = remote.json()
            directory = Path(PREFIX) / meeting / "close_talk"
            if (not entries or remote.links.get("next") or len({r["path"] for r in entries}) != len(entries)
                    or any(r["type"] != "file" or Path(r["path"]).parent != directory or not Path(r["path"]).match("CT_*.wav") for r in entries)):
                raise ValueError(f"Unexpected public headset inventory for {meeting}")
            inputs = dict(pool.map(acquire, entries))
            if any(r["samples"] != frames or r["subtype"] != "PCM_16" for r in inputs.values()):
                raise ValueError(f"Headset and forced-alignment recording clocks differ for {meeting}")
            out = a.output / (sid + ".flac")
            mix_headsets(out, [dict(path=ROOT/name, frames=frames) for name in sorted(inputs)], frames)
            ref = a.output / (sid + ".rttm")
            ref.write_text(refs[0])
            uem = a.output / (sid + ".uem")
            uem.write_text(f"{sid} 1 0.000 {frames / 16000:.7f}\n")
            lineage[sid] = dict(meeting=meeting, reference_ids=[i for i,_ in devices], frames=frames, headsets=inputs)
            print(meeting, len(inputs), "headsets", flush=True)
            yield sid, dict(audio_filepath=str(out.resolve()), offset=0., duration=frames/16000, text="-", label="infer",
                            rttm_filepath=str(ref.resolve()), uem_filepath=str(uem.resolve()))
    save(a.output/"headsets.json", dict(revision=REV, mfa_sha256=MFA_SHA, meetings=lineage))


def ali(a):
    release=json.loads(a.receipt.read_text())
    if len(release["references"])!=20:
        raise ValueError("Wrong number of original meetings")
    def far_inputs():
        for name,item in sorted(release["audio"].items()):
            if "/Test_Ali_far/" not in name:
                continue
            sid=Path(name).stem.rsplit("_",1)[0]
            wav=Path(item["path"])
            if digest(wav)!=item["flac_sha256"]:
                raise ValueError("Released far-field file changed")
            link=a.output/(sid+".flac")
            if not link.exists():
                link.symlink_to(wav.resolve())
            elif link.resolve()!=wav.resolve():
                raise ValueError("Wrong capture for recording ID")
            yield sid,link,item["frames"]
    sources = far_inputs() if a.microphone=="ali-far" else near_mixtures(a,release)
    for sid,link,frames in sources:
        ref=Path(release["references"][sid]["path"])
        if digest(ref)!=release["references"][sid]["sha256"]:
            raise ValueError("Changed forced alignment")
        seconds=frames/16000
        region=a.output/(sid+".uem")
        region.write_text(f"{sid} 1 0.000 {seconds:.7f}\n")
        yield sid, dict(audio_filepath=str(link.absolute()),offset=0.,duration=seconds,text="-",label="infer",
                        rttm_filepath=str(ref.resolve()),uem_filepath=str(region.resolve()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("microphone",choices=["ami-mhm","ali-far","ali-near","nsf-mhm"])
    p.add_argument("output",type=Path)
    p.add_argument("--data",type=Path,default=Path(".runtime/audit16_ami_mhm_mirror"))
    p.add_argument("--receipt",type=Path,default=Path("results/audit_16/web/alimeeting_test.json"))
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    builder = {"ami-mhm":ami, "ali-far":ali, "ali-near":ali, "nsf-mhm":nsf_mhm}[a.microphone]
    records=dict(builder(a))
    if len(records)!={"ami-mhm":16,"ali-far":20,"ali-near":20,"nsf-mhm":80}[a.microphone]:
        raise ValueError("Incomplete original recording set")
    path=a.output/"manifest.jsonl"
    write_jsonl(path,records.values())
    source={sid:{k:digest(row[k]) for k in ["audio_filepath","rttm_filepath","uem_filepath"]} for sid,row in records.items()}
    scopes = {
        "ami-mhm": "Official Mix-Headset PCM, independent pinned download, forced AMI RTTM and AMI test UEM.",
        "ali-far": "Original Test_Ali_far physical channel 0, cited forced alignment, zero collar, full recording UEM. NVIDIA channel-selection recipe not released.",
        "ali-near": "Original 60 near microphones in 20 sessions. Equal-gain PCM mean, zero-padding shorter ends, original start. All headsets of each recording mixed without speaker activity. Exact NVIDIA mix gains and tail convention unconfirmed.",
        "nsf-mhm": "All original close-talk microphones in 80 distinct challenge meetings, equal-gain PCM mean. Both published SC alignment IDs per meeting have identical timing after removing their recording ID. Each unique meeting is scored once. NVIDIA's MHM roster, mixing gains and input waveform hashes are unverified.",
    }
    receipt=dict(microphone=a.microphone,manifest_sha256=digest(path),recordings=source,scope=scopes[a.microphone])
    (a.output/"input_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
