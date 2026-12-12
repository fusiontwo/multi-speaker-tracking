"""Ablate the training-only silence-label fix on a native validation draw and separate training speech."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import soundfile as sf

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"recipes"))
import phasecoder_1p5m_retrain_20261202 as r


def compare(seed, size, channels, window, voices, skip=0):
    def batch(fix):
        rng=np.random.default_rng(seed)
        for i in range(skip+1):
            b=r.assemble(rng,channels,size,window,voices,label_empty_context=fix)
        return b
    old=batch(False)
    corrected=batch(True)
    for key in old.keys()-{"truth","lab","keep_s"}:
        np.testing.assert_array_equal(old[key],corrected[key])
    change=(old["lab"]!=corrected["lab"]).any(axis=1)
    empty=~np.any(old["spc"],axis=1)
    np.testing.assert_array_equal(change,empty&(old["keep_s"]!=0))
    np.testing.assert_array_equal(old["lab"][~change],corrected["lab"][~change])
    assert change.any() and (corrected["keep_s"][change]==0).all()
    for ix in np.flatnonzero(change):
        assert tuple(corrected["lab"][ix])==(r.NO_AZ,r.NO_EL,r.NO_DI)
        assert np.isnan(corrected["truth"][ix]).all()
        spec=np.fft.rfft(old["spc"][ix],n=r.NFFT)
        h=np.fft.rfft(old["rir"][ix].astype(np.float32),n=r.NFFT)
        assert not np.fft.irfft(spec[None]*h,n=r.NFFT)[:,r.LH-1:r.LH-1+r.FRAME].any()
    return dict(changed=np.flatnonzero(change).tolist(),size=size,
                before=old["lab"][change].tolist(),after=corrected["lab"][change].tolist(),
                exact_waveform_peak_on_changed=0,nonzero_contexts=int((~empty).sum()),
                unchanged_labels=int((~change).sum()))


def main():
    window=r.Window()
    window.shards={0:r.load_shard(r.VALBANK)}
    window.keys=[0]
    window.counts=[len(window.shards[0]["length"])]
    val=compare([r.SEED_VAL,4,0],128,4,window,r.load_pool(r.val_pool_files()),skip=1)
    assert val["changed"] == [183-128]
    # Use a genuine 250-ms silent crop from a distinct training recording.
    # Compare the same actual speech around that crop as a non-silent control.
    for path in r.train_pool_files(0,1200):
        x,fs=sf.read(path,dtype="int16")
        assert fs==r.FS
        count=len(x)//r.FRAME
        if not count:continue
        frames=x[:count*r.FRAME].reshape(count,r.FRAME)
        silent=np.flatnonzero(~frames.any(axis=1))
        voiced=np.flatnonzero(frames.any(axis=1))
        if len(silent) and len(voiced):
            break
    else:
        raise RuntimeError("No entirely silent training snippet in the selected speech pool")
    ix=int(silent[0]);jx=int(voiced[0])
    shard=sorted(r.RING.glob("shard-*.npz"))[0]
    window.shards={0:r.load_shard(shard)}
    window.counts=[len(window.shards[0]["length"])]
    training=compare([r.SEED_TRAIN,6,1],64,6,window,[frames[ix],frames[jx]])
    assert training["nonzero_contexts"]>0
    result=dict(validation=val,training=training,training_file=str(path),
        training_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),train_shard=str(shard),
        silent_offset=ix*r.FRAME,voiced_offset=jx*r.FRAME,
        release="new local training plans only; registered validation and existing plans retain their labels")
    (here/"phase-silent-repair.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    main()
