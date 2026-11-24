"""Materialize complete source-checked NeMo AMI-headset and AliMeeting far-field input lists."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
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
        yield sid, out, frames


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
    p.add_argument("microphone",choices=["ami-mhm","ali-far","ali-near"])
    p.add_argument("output",type=Path)
    p.add_argument("--data",type=Path,default=Path(".runtime/audit16_ami_mhm_mirror"))
    p.add_argument("--receipt",type=Path,default=Path("results/audit_16/web/alimeeting_test.json"))
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    records=dict(ami(a) if a.microphone=="ami-mhm" else ali(a))
    if len(records)!={"ami-mhm":16,"ali-far":20,"ali-near":20}[a.microphone]:
        raise ValueError("Incomplete original recording set")
    path=a.output/"manifest.jsonl"
    write_jsonl(path,records.values())
    source={sid:{k:digest(row[k]) for k in ["audio_filepath","rttm_filepath","uem_filepath"]} for sid,row in records.items()}
    scopes = {
        "ami-mhm": "Official Mix-Headset PCM, independent pinned download, forced AMI RTTM and AMI test UEM.",
        "ali-far": "Original Test_Ali_far physical channel 0, cited forced alignment, zero collar, full recording UEM. NVIDIA channel-selection recipe not released.",
        "ali-near": "Original 60 near microphones in 20 sessions. Equal-gain PCM mean, zero-padding shorter ends, original start. All headsets of each recording mixed without speaker activity. Exact NVIDIA mix gains and tail convention unconfirmed.",
    }
    receipt=dict(microphone=a.microphone,manifest_sha256=digest(path),recordings=source,scope=scopes[a.microphone])
    (a.output/"input_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
