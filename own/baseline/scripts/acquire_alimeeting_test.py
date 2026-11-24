"""Read the whole OpenSLR AliMeeting Test archive and retain mono inputs plus original annotations."""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryFile

import requests
import soundfile as sf

from evaluation.http_range_stream import RangeStream
from evaluation.io import digest

URL = "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Test_Ali.tar.gz"
FORCED = "9527b7c64846fb38316a610f32e9d3466bd6d8b7"


class CheckedStream:
    def __init__(self, remote):
        self.remote = remote
        self.sha = hashlib.sha256()
        self.crc = 0
        self.crc64 = ctypes.CDLL(ctypes.util.find_library("lzma")).lzma_crc64
        self.crc64.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
        self.crc64.restype = ctypes.c_uint64

    def read(self, n):
        data = self.remote.read(n)
        self.sha.update(data)
        self.crc = self.crc64(data,len(data),self.crc)
        return data


def pcm_file(payload, dest, kind, scratch):
    expected_channels = 8 if kind == "far" else 1
    original = hashlib.sha256()
    with TemporaryFile(dir=scratch) as tmp:
        while block := payload.read(1<<20):
            tmp.write(block)
            original.update(block)
        tmp.seek(0)
        partial = dest.with_suffix(".partial")
        with sf.SoundFile(tmp) as source:
            if (source.samplerate,source.channels,source.subtype)!=(16000,expected_channels,"PCM_16"):
                raise ValueError(f"Different microphone format for {dest}")
            length = source.frames
            pcm = hashlib.sha256()
            with sf.SoundFile(partial,mode="w",format="FLAC",subtype="PCM_16",channels=1,samplerate=16000) as output:
                for x in source.blocks(blocksize=32768,dtype="int16",always_2d=True):
                    channel = x[:,0]
                    pcm.update(channel.tobytes())
                    output.write(channel)
    h = hashlib.sha256()
    with sf.SoundFile(partial) as f:
        for block in f.blocks(blocksize=65536,dtype="int16"):
            h.update(block.tobytes())
    if h.digest()!=pcm.digest():
        raise ValueError("Lossless encode did not preserve original microphone samples")
    if dest.exists() and digest(dest)!=digest(partial):
        raise ValueError(f"Changed existing audio {dest}")
    partial.replace(dest)
    return dict(archive_member_sha256=original.hexdigest(),frames=length,channels=expected_channels,
                kept_channel=0,pcm16_sha256=pcm.hexdigest(),path=str(dest),flac_sha256=digest(dest))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("--scratch",type=Path,default=Path("/dev/shm"))
    a=p.parse_args()
    meta=requests.get(URL+"?stat=1",headers={"Range":"bytes=0-0"},timeout=30)
    meta.raise_for_status()
    expected_crc=int(meta.headers["x-oss-hash-crc64ecma"])
    archive_size=int(meta.headers["Content-Range"].split("/")[-1])
    files={};others={}
    with RangeStream(URL+"?replay=full1",connections=6,chunk_bytes=4<<20) as remote:
        source=CheckedStream(remote)
        with tarfile.open(fileobj=source,mode="r|gz",bufsize=1<<20) as tar:
            for item in tar:
                if not item.isfile():
                    continue
                name=PurePosixPath(item.name)
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError("Invalid publisher path")
                parts=name.parts
                f=tar.extractfile(item)
                matches=re.fullmatch(r"Test_Ali_(far|near)",parts[1]) if len(parts)>=3 else None
                if name.suffix.lower()==".wav" and matches:
                    kind=matches[1]
                    dest=a.output/kind/(name.stem+".flac")
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    files[str(name)]=pcm_file(f,dest,kind,a.scratch)
                    print(name,len(files),flush=True)
                else:
                    raw=f.read()
                    target=a.output/"other"/str(name)
                    target.parent.mkdir(exist_ok=True,parents=True)
                    if target.exists() and target.read_bytes()!=raw:
                        raise ValueError("Changed original annotation")
                    target.write_bytes(raw)
                    others[str(name)]=hashlib.sha256(raw).hexdigest()
        while source.read(1<<20):
            pass
        if remote.position!=archive_size or source.crc!=expected_crc:
            raise ValueError(f"Downloaded archive checksum differs: {source.crc} != {expected_crc}")
    far={Path(p).stem.rsplit("_",1)[0] for p in files if "/Test_Ali_far/" in p}
    if len(far)!=20:
        raise ValueError("Wrong far-field test roster")
    base=f"https://api.github.com/repos/nttcslab-sp/diar-forced-alignment/git/trees/{FORCED}"
    tree=requests.get(base,params={"recursive":1},timeout=35)
    tree.raise_for_status()
    refs={}
    for obj in tree.json()["tree"]:
        name=PurePosixPath(obj["path"])
        if str(name.parent)!="AliMeeting/Test_Ali_far" or name.suffix!=".rttm":
            continue
        r=requests.get(f"https://raw.githubusercontent.com/nttcslab-sp/diar-forced-alignment/{FORCED}/{name}",timeout=30)
        r.raise_for_status()
        if hashlib.sha1(f"blob {len(r.content)}\0".encode()+r.content).hexdigest()!=obj["sha"]:
            raise ValueError("Publisher's forced reference Git blob mismatch")
        dest=a.output/"alignment"/name.name; dest.parent.mkdir(exist_ok=True);dest.write_bytes(r.content)
        refs[name.stem]=dict(path=str(dest),sha256=digest(dest),git_blob=obj["sha"])
    if refs.keys()!=far:
        raise ValueError("Alignment roster differs from original microphone roster")
    a.receipt.parent.mkdir(exist_ok=True,parents=True)
    a.receipt.write_text(json.dumps(dict(source=URL,archive_bytes=archive_size,archive_crc64=source.crc,
        archive_sha256=source.sha.hexdigest(),audio=files,annotations=others,forced_git=FORCED,references=refs),indent=2)+"\n")


if __name__=="__main__":
    main()
