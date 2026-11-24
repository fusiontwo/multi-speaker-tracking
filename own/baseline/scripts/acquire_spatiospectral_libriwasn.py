"""Fetch the exact four-channel array, four phones and VAD for the 120 paper meetings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from zipfile import ZipFile

import requests
import soundfile as sf

from common.file_hash import sha256_file
from scripts.fetch_locata import RangeReader

RECORD = "10952434"
DEVICES = {"asnupb7":4, "Pixel6a":1, "Pixel6b":1, "Pixel7":1, "Xiaomi":1}


class ParallelArchiveReader(RangeReader):
    """Read each large ZIP payload through bounded, independently checked HTTP ranges."""
    def __init__(self, url, size, pool):
        super().__init__(url, size)
        self.workers = pool
        self.local = threading.local()

    def _range(self, bounds):
        if not hasattr(self.local, "reader"):
            self.local.reader = RangeReader(self.url, self.size)
        return self.local.reader.fetch(*bounds)

    def fetch(self, start, stop):
        chunk = 256 * 1024
        if stop - start <= chunk:
            return super().fetch(start, stop)
        bounds = [(i, min(i + chunk, stop)) for i in range(start, stop, chunk)]
        return b"".join(self.workers.map(self._range, bounds))


def member_type(path):
    if path.parts[-2:] == ("vad", "speaker.csv"):
        return "vad"
    if path.parent.name != "record" or path.suffix != ".wav":
        return None
    fields = path.name.split("_")
    device = fields[2] if fields[0]=="Raspi" else fields[0]
    return device if device in DEVICES else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("--archives-at-once",type=int, choices=(1, 2, 3), default=1)
    a = p.parse_args()
    a.audio.mkdir(parents=True,exist_ok=True)
    a.evidence.mkdir(parents=True,exist_ok=True)
    source = requests.get(f"https://zenodo.org/api/records/{RECORD}/files",timeout=40)
    source.raise_for_status()
    archives = [f for f in source.json()["entries"] if f["key"].startswith("LibriWASN_") and f["key"].endswith(".zip")]
    if len(archives)!=12:
        raise ValueError("Expected two original rooms and six overlap conditions")
    roster = set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    def collect(item):
        room = item["key"].split("_")[1]
        url, size = item["links"]["content"], item["size"]
        with ThreadPoolExecutor(4) as pool, ZipFile(ParallelArchiveReader(url,size,pool)) as z:
            members = {}
            for info in z.infolist():
                path = Path(info.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid ZIP member {path}")
                device = member_type(path) if not info.is_dir() else None
                if device is None:
                    continue
                sid = path.parent.parent.name
                if (sid,device) in members or sid not in roster:
                    raise ValueError(f"Unrecognized or duplicate archive member {path}")
                members[sid,device] = info
            ids = {sid for sid,dev in members}
            if len(ids)!=10 or set(members)!={(sid,dev) for sid in ids for dev in [*DEVICES,"vad"]}:
                raise ValueError(f"Incomplete rooms/devices in {item['key']}")
            index = dict(archive=item["key"], bytes=size, published_checksum=item["checksum"], url=url,
                         members={i.filename:dict(bytes=i.file_size,crc32=i.CRC) for i in members.values()})
            (a.evidence/(item["key"]+".json")).write_text(json.dumps(index,indent=2)+"\n")
            for sid in sorted(ids):
                dest = a.audio/room/sid
                dest.mkdir(parents=True,exist_ok=True)
                for device in ["asnupb7", "vad", "Pixel6a", "Pixel6b", "Pixel7", "Xiaomi"]:
                    member = members[sid,device]
                    proof = dest/(device+".json")
                    target = dest/(device+(".csv" if device=="vad" else ".flac"))
                    if proof.exists():
                        r = json.loads(proof.read_text())
                        if r["member"]!=member.filename or r["crc32"]!=member.CRC or sha256_file(target)!=r["local_sha256"]:
                            raise ValueError(f"Changed archive member {proof}")
                        continue
                    if shutil.disk_usage(dest).free < 81*(1<<30):
                        raise OSError("Insufficient headroom to retrieve and verify another original recording")
                    with tempfile.TemporaryDirectory(dir=dest) as scratch:
                        wav = Path(scratch)/"member"
                        # ZipFile validates the original member CRC at EOF.
                        for attempt in range(3):
                            try:
                                with z.open(member) as src, wav.open("wb") as dst:
                                    shutil.copyfileobj(src,dst,4<<20)
                                break
                            except (OSError,requests.RequestException):
                                if attempt==2: raise
                                time.sleep(3*(1+attempt))
                        row = dict(archive=item["key"],member=member.filename,crc32=member.CRC,
                                   original_bytes=wav.stat().st_size,original_sha256=sha256_file(wav))
                        if row["original_bytes"]!=member.file_size:
                            raise IOError("Truncated WAV/annotation")
                        if device=="vad":
                            os.replace(wav,target)
                        else:
                            flac = Path(scratch)/"original.flac"
                            pcm = hashlib.sha256()
                            with sf.SoundFile(wav) as src:
                                if src.subtype!="PCM_16" or src.samplerate!=16000 or src.channels!=DEVICES[device]:
                                    raise ValueError(f"Native format differs: {member.filename}, {src}")
                                row.update(channels=src.channels,frames=len(src),sample_rate=src.samplerate)
                                with sf.SoundFile(flac,"w",16000,src.channels,subtype="PCM_16") as dst:
                                    for block in src.blocks(blocksize=65536,dtype="int16"):
                                        pcm.update(block.tobytes())
                                        dst.write(block)
                            verified = hashlib.sha256()
                            with sf.SoundFile(flac) as src:
                                for block in src.blocks(blocksize=65536,dtype="int16"):
                                    verified.update(block.tobytes())
                            if pcm.digest()!=verified.digest():
                                raise ValueError("Converted FLAC differs from original PCM")
                            row["pcm_sha256"]=pcm.hexdigest()
                            os.replace(flac,target)
                        row["local_sha256"]=sha256_file(target)
                        tmp = Path(scratch)/"receipt"
                        tmp.write_text(json.dumps(row,indent=2)+"\n")
                        os.replace(tmp,proof)
                    print(room,sid,device,flush=True)
        return room,ids
    with ThreadPoolExecutor(a.archives_at_once) as pool:
        ids = set()
        for room,sessions in pool.map(collect, sorted(archives,key=lambda f:f["key"])):
            ids.update((room,s) for s in sessions)
    if ids!={(room,s) for room in ("200","800") for s in roster}:
        raise ValueError("Incomplete full LibriWASN cohort")
    recordings = {f"{room}/{sid}":{d:sha256_file(a.audio/room/sid/(d+".json")) for d in [*DEVICES,"vad"]} for room,sid in sorted(ids)}
    (a.evidence/"complete.json").write_text(json.dumps(dict(zenodo=RECORD, recordings=recordings),indent=2)+"\n")


if __name__ == "__main__":
    main()
