"""Compare native CPU extraction with grouped attention on two complete, independent extracts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

here=Path(__file__).resolve().parent
root=here.parents[1]
art=(root/".artifacts").resolve()
outputs=art/"outputs"


def run():
    archive=outputs/"spatex-research-20261130"
    interface=json.loads((archive/"interface.json").read_bytes())
    scene=Path(interface["scene"])
    published=outputs/"spatex-trackb-20261130/Testset/seg_2s"/scene.parent/"mixture"/(scene.name+".wav")
    real=outputs/"locata-research-cli-20261207"
    scores={}
    with tempfile.TemporaryDirectory(dir=outputs) as tmp:
        work=Path(tmp)
        path=work/"locata-2s.wav"
        wav,rate=sf.read(real/"4-8000/locata-task2-dev1.wav",frames=16000,always_2d=True,dtype="float32")
        sf.write(path,wav,rate,subtype="FLOAT")
        for name,audio,geo,angle in (("author_scene",published,archive/"interface/geometry.json",interface["azimuth_deg"]),
                                    ("locata_dev",path,real/"geometry-4.json",0)):
            values=[]
            for grouped in (False,True):
                dest=work/f"{name}-{grouped}.wav"
                cmd=["python3","-B","-m","research_baseline.inference","spatex",str(audio),str(dest),"--geometry",str(geo),"--azimuth",str(angle)]
                if grouped:cmd.extend(["--attention-groups","4"])
                subprocess.run(cmd,check=True,cwd=root)
                y,sr=sf.read(dest,always_2d=True,dtype="float32")
                assert sr==8000 and np.isfinite(y).all()
                values.append(y)
            if name=="author_scene":
                ref,sr=sf.read(archive/"interface/cli_output.wav",always_2d=True,dtype="float32")
                assert np.array_equal(values[0],ref)
            delta=values[0].astype("float64")-values[1]
            scores[name]=dict(sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in values],
                shape=list(values[0].shape),changed=int(np.count_nonzero(delta)),max_abs=float(abs(delta).max()),
                rms=float(np.sqrt(np.mean(delta**2))),native_rms=float(np.sqrt(np.mean(values[0]**2))))
    (here/"spatex-attention-groups.json").write_text(json.dumps(scores,indent=1)+"\n")


if __name__=="__main__":run()
