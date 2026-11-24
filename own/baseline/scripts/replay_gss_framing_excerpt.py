"""Hold the published microphone waveform, separator, seed and a previously fixed diagnostic crop constant."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from baselines.spatiospectral_diarization.paper_libricss import local_paths
from evaluation.io import digest, read_jsonl
from evaluation.rebuild.libricss_gss import activity_mask, separate_recording, separate_frames


def replay(manifest, masks, previous, work, full_clock):
    local_paths()
    import paderbox as pb
    old=json.loads(previous.read_text())
    sid=old["session"]
    record,=[r for r in read_jsonl(manifest) if r["dataset"]=="libricss" and r["session"]==sid]
    wave=Path(record["recordings"][0]["audio_paths"][0])
    mask=masks/sid/"diarization_estimates_mm_libricss.rttm"
    if digest(wave)!=old["original_wave_sha256"] or digest(mask)!=old["original_mask_sha256"]:
        raise ValueError("Original frozen crop changed")
    start=old["start_sample"]
    end=start+old["length"]
    if full_clock:
        start=((start+255)//256)*256
    mix,sr=sf.read(wave,start=start,stop=end,dtype="float32",always_2d=True)
    original=pb.array.interval.rttm.from_rttm_str(mask.read_text(),shape=(sf.info(wave).frames,))[sid]
    work.mkdir(exist_ok=False,parents=True)
    cut=work/"crop.rttm"
    cut.write_text(pb.array.interval.rttm.to_rttm_str({sid:{s:a[start:end] for s,a in original.items()}})+"\n")
    conditions={}
    for framing in ("center","upstream-majority"):
        np.random.seed(7)
        out=work/framing
        if full_clock:
            ids,full=activity_mask(mask,sf.info(wave).frames,sr,framing)
            active=full[:,start//256:start//256+(len(mix)-1024)//256+1]
            keep=np.any(active, axis=1)
            ids=[speaker for speaker, k in zip(ids,keep,strict=True) if k]
            active=active[keep]
            if "bool" not in np.__dict__: np.bool = np.bool_
            pieces,_,_=separate_frames(mix,sr,ids,active,out,"segment","time")
        else:
            ids,active=activity_mask(cut,len(mix),sr,framing)
            pieces,_,_=separate_recording(mix,sr,cut,out,"segment","time",framing)
        waves=[]
        for piece in pieces:
            signal,sample_rate=sf.read(out/piece["file"],dtype="float32")
            if sample_rate!=sr: raise ValueError("Sample rate changed")
            waves.append(dict(speaker=piece["speaker"], start=piece["start"], samples=len(signal),
                              file=piece["file"], sha256=piece["sha256"],
                              pcm_sha256=hashlib.sha256(signal.astype("<f4").tobytes()).hexdigest()))
        conditions[framing]=dict(active=dict(zip(ids,map(int,active.sum(axis=1)),strict=True)),waves=waves)
    return dict(crop_registration_sha256=digest(previous),source_audio_sha256=digest(wave),source_mask_sha256=digest(mask),
                crop_mask_sha256=digest(cut),session=sid,start_sample=start,samples=len(mix),initialization="time",
                beamformer="segment",numpy_seed=7,activity_clock="original meeting" if full_clock else "excerpt-relative",conditions=conditions,
                scope="Same 14-second real excerpt as the earlier extractor regression. Word error requires whole-cohort recognition.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","masks","previous","work","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--full-clock",action="store_true")
    a=p.parse_args()
    r=replay(a.manifest,a.masks,a.previous,a.work,a.full_clock)
    with a.output.open("x") as f:
        json.dump(r,f,indent=2)
        f.write("\n")
    print(r["conditions"])
