"""Verify every historical input and compare decoded AISHELL-4 samples across the two installations."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf

here=Path(__file__).resolve().parent
root=here.parents[1]
art=root/".artifacts"
live=Path("/dev/shm")/f"official-sox-{os.getuid()}"
durable=art/"staging/shm-relocated"/live.name

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def compare(fa,fb):
    hashes=[hashlib.sha256(),hashlib.sha256()]
    hist=Counter()
    with sf.SoundFile(fa) as a,sf.SoundFile(fb) as b:
        assert a.samplerate==b.samplerate==16000 and a.channels==b.channels==1 and a.frames==b.frames
        assert a.subtype==b.subtype=="PCM_16"
        for x,y in zip(a.blocks(262144,dtype="int16"),b.blocks(262144,dtype="int16"),strict=True):
            for h,v in zip(hashes,(x,y)):h.update(v.astype("<i2",copy=False).tobytes())
            diff=y.astype(np.int32)-x
            values,n=np.unique(diff,return_counts=True)
            hist.update(dict(zip(map(int,values),map(int,n))))
        assert sum(hist.values())==a.frames
        return dict(frames=a.frames,pcm_sha256=[h.hexdigest() for h in hashes],delta_lsb=dict(hist))

def run():
    rows={}
    for model in ["diarizen","diarizen-v2"]:
        evidence=json.loads((root/f"evidence/inputs/{model}-aishell-independent.json").read_text())
        result={}
        for row in evidence["rows"]:
            uid=row["uid"]
            files=[]
            for folder,side in [(model+"-aishell4-sox","primary"),(model+"-independent-aishell4","independent")]:
                p=art/"outputs"/folder/(uid+".flac")
                if p.is_symlink() and not p.exists():
                    dest=p.readlink()
                    p=durable/dest.relative_to(live)
                assert sha(p)==row[side]["mono_sha256"]
                files.append(p)
            result[uid]=dict(**compare(*files),raw_sha256=row["primary"]["raw_sha256"],DER_delta_pp=row["DER_delta_pp"])
        rows[model]=result
    if not os.path.lexists(live):
        live.symlink_to(durable.resolve(),target_is_directory=True)
    for model in ["diarizen","diarizen-v2"]:
        assert all((art/"outputs"/(model+"-independent-aishell4")/(u+".flac")).is_file() for u in rows[model])
    (here/"diarizen-pcm.json").write_text(json.dumps(rows,indent=1)+"\n")

if __name__=="__main__":run()
