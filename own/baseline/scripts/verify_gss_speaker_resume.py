"""Compare interrupted and uninterrupted separation from a fixed original multichannel input."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from baselines.spatiospectral_diarization.paper_libricss import local_paths
from evaluation.io import digest, read_jsonl
from evaluation.rebuild.libricss_gss import activity_mask, separate_frames


def signatures(pieces, folder):
    out = []
    for piece in pieces:
        wave, sr = sf.read(folder/piece["file"],dtype="float32")
        out.append(dict(speaker=piece["speaker"],start=piece["start"],sample_rate=sr,frames=len(wave),
                        pcm_f32le_sha256=hashlib.sha256(wave.astype("<f4",copy=False).tobytes()).hexdigest()))
    return out


def verify(manifest, masks, work):
    local_paths()
    if "bool" not in np.__dict__:
        np.bool = np.bool_
    from spatiospectral_diarization.extraction import gss as module
    records = sorted((r for r in read_jsonl(manifest) if r["dataset"] == "libricss"),key=lambda r:r["session"])
    r = records[0]
    audio = Path(r["recordings"][0]["audio_paths"][0])
    mask = masks/r["session"]/"diarization_estimates_mm_libricss.rttm"
    names, full = activity_mask(mask,sf.info(audio).frames,16000,"upstream-majority")
    # First 14-second window with two sustained estimated speakers; no reference labels or transcripts.
    size = 224000
    width = 1+(size-1024)//256
    for frame in range(0,full.shape[1]-width,125):
        cut = full[:,frame:frame+width]
        keep = cut.sum(axis=1) >= 140
        if sum(keep) >= 2:
            break
    else:
        raise ValueError("No two-speaker crop in the prespecified meeting")
    start = frame*256
    mix, rate = sf.read(audio,start=start,frames=size,always_2d=True,dtype="float32")
    assert rate==16000 and mix.shape==(size,7)
    ids = [s for s,k in zip(names,keep) if k]
    contract = dict(audio=digest(audio),mask=digest(mask),start_sample=start,samples=size,framing="upstream-majority")
    work.mkdir(parents=True,exist_ok=False)
    args = (mix,rate,ids,cut[keep])
    fullout, partial = work/"uninterrupted", work/"resumed"
    np.random.seed(7)
    complete = separate_frames(*args,fullout,"segment","time")[0]
    real = module.gss
    def interrupt(i,*args,**kwargs):
        if i==1:
            raise InterruptedError("Deliberate recording interruption after the first speaker")
        return real(i,*args,**kwargs)
    np.random.seed(7)
    with patch.object(module,"gss",interrupt):
        try:
            separate_frames(*args,partial,"segment","time",contract)
        except InterruptedError:
            pass
        else:
            raise ValueError("Interruption was not tested")
    called = []
    def recover(i,*args,**kwargs):
        called.append(i)
        return real(i,*args,**kwargs)
    with patch.object(module,"gss",recover):
        resumed = separate_frames(*args,partial,"segment","time",contract)[0]
    s = signatures(complete,fullout)
    if (called != list(range(1,len(ids))) or {row["speaker"] for row in s} != set(ids)
            or signatures(resumed,partial) != s):
        raise ValueError("Completed-speaker reuse, PCM or recording clock mismatch")
    return dict(session=r["session"],original=contract,interrupted_after=ids[0],recomputed_speakers=[ids[i] for i in called],
                all_outputs_equal=True,outputs=s)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","masks","work","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=verify(a.manifest,a.masks,a.work)
    with a.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(result["session"],len(result["outputs"]),flush=True)
