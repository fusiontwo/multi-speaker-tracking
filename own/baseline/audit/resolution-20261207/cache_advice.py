"""Release clean page cache from completed runs through their own open read-only file handles."""
import ctypes
import json
import mmap
import os
import argparse
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/".artifacts"
libc=ctypes.CDLL(None,use_errno=True)


def resident(f):
    size=os.fstat(f.fileno()).st_size
    pages=(size+mmap.PAGESIZE-1)//mmap.PAGESIZE
    with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as view:
        vec=(ctypes.c_ubyte*pages)()
        addr=ctypes.addressof(ctypes.c_char.from_buffer(view))
        if libc.mincore(ctypes.c_void_p(addr),ctypes.c_size_t(size),vec)!=0:
            raise OSError(ctypes.get_errno(),"mincore")
        return bytes(vec).count(b"\x01")*mmap.PAGESIZE


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--completed-outputs", action="store_true")
    args=parser.parse_args()
    binding=json.loads((ROOT/"audit/completion-20261203/acceptance/pass-bindings.json").read_text())
    # Exclude weights needed by outstanding diarization and Dixtral inference.
    files=list((ART/"outputs").glob("nemo-*/predictions.pt"))
    files += list((ART/"outputs").glob("nemotron-paperfaithful-*/*/predictions.pt"))
    files += [Path(p) for p in binding["verified_checkpoints"] if "/dicow/" in p or "/community/" in p]
    files += list((ART/"data/public-audio-cache/rsl2019").glob("*.wav"))
    if args.completed_outputs:
        # Completed, inactive derived outputs only. The advice discards clean cached pages.
        for run in (ART/"outputs").iterdir():
            if run.is_dir() and (run/"score.json").is_file():
                files.extend(p for p in run.rglob("*") if not p.is_symlink() and p.is_file() and p.stat().st_size>=2**20)
        import subprocess
        git=Path(subprocess.check_output(["git","rev-parse","--absolute-git-dir"],text=True).strip())
        files.extend((git/"objects/pack").glob("*.pack"))
    totals=[0,0]
    rows=[]
    seen=set()
    for p in files:
        if not p.is_file() or p.stat().st_size<1024**2:continue
        stat=p.stat()
        if (stat.st_dev,stat.st_ino) in seen:continue
        seen.add((stat.st_dev,stat.st_ino))
        with p.open("rb") as f:
            before=resident(f)
            if before:
                os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                after=resident(f)
                rows.append(dict(file=str(p),before=before,after=after))
                totals[0]+=before
                totals[1]+=after
    print(json.dumps(dict(before_bytes=totals[0],after_bytes=totals[1],files=rows),indent=1))


if __name__=="__main__":
    main()
