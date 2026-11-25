"""Check the independent Table VIII and LibriWASN source registrations against files actually on disk."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import zlib

import soundfile as sf

from common.file_hash import sha256_file

BASE=Path("results/audit_16/confirm_20261125")


def diarizen():
    root=BASE/"diarizen_table_viii"
    populations=json.loads((root/"population_six.json").read_text())["datasets"]
    checked={}
    for name,registration in populations.items():
        folder=root/name
        index=folder/"roster.json"
        entries=json.loads(index.read_text())
        if sha256_file(index)!=registration["roster_sha256"] or set(entries["sessions"])!=entries["recordings"].keys():
            raise ValueError(f"Changed roster for {name}")
        if any(sha256_file(folder/p)!=v for p,v in entries["references"].items()):
            raise ValueError(f"Changed scored reference in {name}")
        for sid,r in entries["recordings"].items():
            info=sf.info(r["path"])
            if (info.samplerate,info.frames)!=(16000,r["frames"]) or sha256_file(r["path"])!=r["sha256"]:
                raise ValueError(f"Changed input waveform in {name}/{sid}")
        checked[name]=dict(recordings=len(entries["sessions"]),roster_sha256=sha256_file(index),
                           references=entries["references"],frames=sum(r["frames"] for r in entries["recordings"].values()))
    return checked


def libriwasn():
    root=BASE/"libriwasn"
    data=Path("data_external/spatiospectral_libriwasn")
    release=json.loads((root/"complete.json").read_text())
    indices={p.name[:-5]:json.loads(p.read_text())["members"] for p in root.glob("*.zip.json")}
    roster=set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    if (release["zenodo"]!="10952434" or len(indices)!=12 or
        set(release["recordings"])!={f"{room}/{sid}" for room in ("200","800") for sid in roster}):
        raise ValueError("Incomplete source release")
    counts=Counter()
    for key,receipts in release["recordings"].items():
        if set(receipts)!={"asnupb7","Pixel6a","Pixel6b","Pixel7","Xiaomi","vad"}:
            raise ValueError(f"Missing published device in {key}")
        for name,expected in receipts.items():
            proof=data/key/(name+".json")
            m=json.loads(proof.read_text())
            member=indices[m["archive"]][m["member"]]
            p=proof.with_suffix(".csv" if name=="vad" else ".flac")
            if (sha256_file(proof)!=expected or sha256_file(p)!=m["local_sha256"] or
                    member["bytes"]!=m["original_bytes"] or member["crc32"]!=m["crc32"]):
                raise ValueError(f"Different retained member {key}/{name}")
            if name=="vad":
                if sha256_file(p)!=m["original_sha256"] or zlib.crc32(p.read_bytes())!=member["crc32"]:
                    raise ValueError("Reference differs from archive")
            else:
                h=sha256()
                with sf.SoundFile(p) as wav:
                    if (wav.channels,wav.samplerate,len(wav))!=(m["channels"],16000,m["frames"]):
                        raise ValueError(f"Different original sample clock for {p}")
                    for block in wav.blocks(blocksize=65536,dtype="int16"):
                        h.update(block.astype("<i2",copy=False).tobytes())
                if h.hexdigest()!=m["pcm_sha256"]:
                    raise ValueError(f"Decoded PCM disagrees with original WAV registration for {p}")
            counts[name]+=1
    return dict(registered_meetings=len(release["recordings"]),verified=dict(counts),
        archive_sha256={name:sha256_file(root/(name+".json")) for name in indices},
        source_registration_sha256=sha256_file(root/"complete.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=("diarizen","libriwasn"))
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=diarizen() if args.dataset=="diarizen" else libriwasn()
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(args.dataset,result)
