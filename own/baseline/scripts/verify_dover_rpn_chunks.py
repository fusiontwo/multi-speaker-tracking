"""Verify every native RPNSD AMI training window and populate its original feature/label index."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import soundfile as sf

from common.file_hash import sha256_file


def verify(work, evidence):
    receipt = json.loads((evidence/"forced_words.json").read_text())
    src, chunks = work/"source", work/"chunks"
    data = chunks/"data"
    data.mkdir(exist_ok=True)
    expected = Counter()
    for sid,obj in receipt["per_meeting"].items():
        duration = obj["frames"]/16000
        count = math.ceil(duration/10)
        for i in range(count):
            start = int(duration)-10 if i==count-1 else 10*i
            expected[f"{sid}-{start*100}-{(start+10)*100}"] += 1
    def scp(name):
        return {k:Path(v) for k,v in (line.split(maxsplit=1) for line in (chunks/name).read_text().splitlines())}
    waves, targets = scp("wav.scp"), scp("label.scp")
    if expected.keys()!=waves.keys() or expected.keys()!=targets.keys():
        raise ValueError("Native chunks do not cover the full train-only input set")
    speakers=receipt["speakers"]
    rows=[]
    for sid,wav in sorted(waves.items()):
        info=sf.info(wav)
        if (info.frames,info.samplerate,info.channels)!=(80000,8000,1):
            raise ValueError(f"Unexpected native window format for {sid}")
        lab=targets[sid]
        labels=lab.read_text().splitlines()
        for line in labels:
            f=line.split()
            start,length=float(f[3]),float(f[4])
            if f[1]!=sid or not 0<=start<=10 or not 0<=length<=10-start+1e-6 or not 0<=int(f[7])<speakers:
                raise ValueError(f"Invalid native target for {sid}")
        (data/(sid+".txt")).write_text(f"{sid} 10.0 {lab} {wav}\n")
        rows.append(dict(id=sid,wav_sha256=sha256_file(wav),labels_sha256=sha256_file(lab),boxes=len(labels)))
    f=evidence/"chunks.jsonl"
    f.write_text("".join(json.dumps(r)+"\n" for r in rows))
    result=dict(source_proof=sha256_file(evidence/"forced_words.json"),chunks=len(rows),
                requested_windows=sum(expected.values()),duplicate_final_windows=sum(expected.values())-len(rows),
                silent_windows=sum(r["boxes"]==0 for r in rows),train_meetings=receipt["training_meetings"],
                manifest_sha256=sha256_file(f),wav_scp_sha256=sha256_file(chunks/"wav.scp"),
                label_scp_sha256=sha256_file(chunks/"label.scp"),speaker_indices_sha256=sha256_file(src/"spk2idx"))
    (evidence/"chunk_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("evidence",type=Path)
    a=p.parse_args()
    print(verify(a.work,a.evidence))
