"""Replay native room sampling and locate contradictory source labels on exact digital silence."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"recipes"))
import phasecoder_1p5m_retrain_20261202 as r


def replay(split):
    validation = split=="dev"
    shard = r.VALBANK if validation else sorted(r.RING.glob("shard-*.npz"))[0]
    files = r.val_pool_files() if validation else r.train_pool_files(0,600)
    voices = r.load_pool(files)
    window = r.Window()
    window.shards={0:r.load_shard(shard)}
    window.keys=[0]
    window.counts=[len(window.shards[0]["length"])]
    modes = {}
    for n in range(3,9):
        rng=np.random.default_rng([r.SEED_VAL if validation else r.SEED_TRAIN,n,0])
        rows=[]
        drops=0
        # Retain the reference B=128 draw sequence and the complete registered
        # development sample count. Digital silence needs no tolerance or VAD.
        for offset in range(0,r.CFG["val_per_mics"],128):
            b=r.assemble(rng,n,128,window,voices)
            drops+=int((b["keep_s"]==0).sum())
            for i in np.flatnonzero((b["keep_s"]==1)&~np.any(b["spc"],axis=1)):
                spec=np.fft.rfft(b["spc"][i],r.NFFT)
                rir=np.fft.rfft(b["rir"][i].astype(np.float32),r.NFFT)
                wave=np.fft.irfft(spec[None]*rir,r.NFFT)[:,r.LH-1:r.LH-1+r.FRAME]
                assert not np.any(wave) and b["lab"][i,0] != r.NO_AZ
                rows.append(dict(index=offset+int(i),label=b["lab"][i].tolist(),truth=b["truth"][i].tolist(),
                    wave_maxabs=float(np.abs(wave).max()),rir_sha256=hashlib.sha256(b["rir"][i].tobytes()).hexdigest()))
        modes[n]=dict(samples=r.CFG["val_per_mics"],explicit_drops=drops,silent_source_labels=rows)
    return dict(shard=str(shard),file_count=len(files),microphones=modes)


if __name__=="__main__":
    out={k:replay(k) for k in ("dev","train")}
    (here/"phase-silent-inputs.json").write_text(json.dumps(out,indent=1)+"\n")
