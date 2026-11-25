"""Register a seven-microphone real-conversation panel from the public NOTSOFAR meeting release."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file
from evaluation.public_array import validate


def registered_turns(transcript):
    entries = sorted(enumerate(transcript), key=lambda item: (item[1]["start_time"], item[0]))
    chosen = {}
    overlap = None
    for i, turn in entries:
        words = [entry[0] for entry in turn["word_timing"]]
        if len(words) < 4 or any(not word.strip() for word in words):
            continue
        chosen.setdefault(turn["speaker_id"], i)
        if overlap is None and any(
            other["speaker_id"] != turn["speaker_id"]
            and max(other["start_time"],turn["start_time"]) < min(other["end_time"],turn["end_time"])
            for other in transcript
        ):
            overlap = i
    if set(chosen) != {turn["speaker_id"] for turn in transcript} or overlap is None:
        raise ValueError("Registration requires an eligible turn per speaker and a turn overlapping another speaker")
    return sorted({*chosen.values(), overlap})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("clips", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    records = [r for r in map(json.loads,args.sessions.open()) if r["dataset"]=="notsofar"]
    args.clips.mkdir(parents=True,exist_ok=True)
    rows, sources = [], {}
    aliases = defaultdict(set)
    for split, release in (("dev","240825.1_dev1"),("test","240825.1_eval_full_with_GT")):
        rooms = {}
        for session in sorted((r for r in records if r["split"]==split), key=lambda r:(r["metadata"]["Room"],r["session"])):
            rooms.setdefault(session["metadata"]["Room"],session)
        if len(rooms)<2:
            raise ValueError("Insufficient registered rooms")
        for room,session in list(rooms.items())[:2]:
            if Path(session["split_authority"]).name!=release:
                raise ValueError("Unexpected release for this split")
            sid = session["session"]
            device, = [v for v in session["recordings"] if v["recording"]=="mc_plaza_0"]
            channels = list(map(Path,device["audio_paths"]))
            parent = channels[0].parents[1]
            ref = parent/"gt_transcription.json"
            registry = parent/"devices.json"
            registered, = [d for d in json.loads(registry.read_text()) if d["device_name"]=="plaza_0" and d["is_mc"]]
            if (channels != [parent/name for name in registered["wav_file_names"].split(",")]
                    or len(channels)!=7 or sha256_file(ref)!=session["annotation_sha256"]):
                raise ValueError("Recording, channel order or reference changed")
            for path in channels:
                info = sf.info(path)
                if (info.channels,info.samplerate,info.frames,info.subtype)!=(1,16000,device["frames"],"PCM_16"):
                    raise ValueError(f"Unexpected released audio format in {path}")
            transcript = json.loads(ref.read_text())
            sources[sid] = dict(room=room,release=release,device="plaza_0",
                channels={str(p):sha256_file(p) for p in channels},device_registry_sha256=sha256_file(registry),reference_sha256=sha256_file(ref))
            for i in registered_turns(transcript):
                turn = transcript[i]
                start,stop = [round(float(turn[k])*16000) for k in ("start_time","end_time")]
                if not 0<=start<stop<=device["frames"]:
                    raise ValueError("Invalid annotated time span")
                samples = np.column_stack([sf.read(p,start=start,stop=stop,dtype="int16")[0] for p in channels])
                path = args.clips/f"{sid}_{i}.wav"
                if not path.exists():
                    sf.write(path,samples,16000,subtype="PCM_16")
                readback,rate = sf.read(path,always_2d=True,dtype="int16")
                if rate!=16000 or not np.array_equal(readback,samples):
                    raise ValueError(f"Stored clip differs from original signed channel samples in {path}")
                speaker = turn["speaker_id"]
                aliases[split].add(speaker)
                rows.append(dict(id=f"{sid}/{i}",session=sid,group=room,split=split,speaker=f"{sid}/{speaker}",
                    source_id=f"{sid}/{i}",path=str(path),audio_sha256=sha256_file(path),frames=stop-start,
                    start_sample=start,stop_sample=stop,reference=" ".join(w[0] for w in turn["word_timing"]),
                    annotation_sha256=sha256_file(ref),overlapped=any(
                        v["speaker_id"]!=speaker and max(turn["start_time"],v["start_time"])<min(turn["end_time"],v["end_time"])
                        for v in transcript)))
    plan = dict(dataset="NOTSOFAR-1",sample_rate=16000,channels=7,subset_size=2,max_lag_samples=12,
        scope="Plaza 0. First meeting in each of the first two room IDs per split. First >=4 timed-word turn per speaker plus first eligible overlapping turn. Known boundaries and speaker.",
        reference="Release word_timing tokens, baseline space-delimited uppercase; session-scoped speaker aliases",
        registration_sha256=sha256_file(args.sessions),source_recordings=sources,
        shared_development_test_aliases=sorted(aliases["dev"] & aliases["test"]),rows=rows)
    validate(plan)
    with args.manifest.open("x") as f:
        json.dump(plan,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
