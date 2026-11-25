"""Decode the first four chronological segments of the last OV40 meeting across three fixed GSS arms."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

import soundfile as sf

from baselines.spatiospectral_diarization.run import ROOT, REPOS
from common.file_hash import sha256_file
from evaluation.rebuild.libricss_gss_asr import recognize_segment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    for repo in REPOS:
        sys.path.insert(0,str(ROOT/"vendor"/repo))
    import torch
    from libriwasn.asr.espnet_wrapper import ESPnetASR, ModelDownloader
    import libriwasn.asr.espnet_wrapper as wrapper
    sid="overlap_ratio_40.0_sil0.1_1.0_session9_actual39.9"
    roots={k:Path(".runtime")/d/sid for k,d in [("time_segment","repro16_gss_corpus"),
           ("time_switching","audit16_switching"),("estimated_tf_switching","audit16_switching_tf")]}
    receipts={k:json.loads((p/"receipt.json").read_text()) for k,p in roots.items()}
    recording=next(r for r in map(json.loads,open("results/manifests/sessions.jsonl")) if r["session"]==sid)
    raw=sha256_file(recording["recordings"][0]["audio_paths"][0])
    if len({r["mask_sha256"] for r in receipts.values()})!=1 or any(r["audio_sha256"]!=raw for r in receipts.values()):
        raise ValueError("Different original capture or estimated activity")
    segments={k:sorted(r["segments"],key=lambda s:(s["start"],s["speaker"])) for k,r in receipts.items()}
    roster=segments["time_segment"]
    indexed={k:{(s["speaker"],s["file"]):s for s in items} for k,items in segments.items()}
    if any(len(v)!=len(roster) or v.keys()!=indexed["time_segment"].keys() for v in indexed.values()):
        raise ValueError("Changed speaker or segment ordinal; the paired test requires an explicit correspondence")
    archive=Path(".runtime/repro16_espnet/from_officials.zip")
    cache=archive.parent/"cache"
    sha=sha256_file(archive)
    if sha!="a98f8ff5f60540445bea28336e5a77afb6b3bec47e0e07816e089e2203a3717d":
        raise ValueError("Different downstream ASR")
    asr=ESPnetASR.__new__(ESPnetASR)
    with (cache/".unpack.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        asr.espnet_model_kwargs=ModelDownloader(str(cache)).unpack_local_file(str(archive))
    tokenizer=Path(asr.espnet_model_kwargs["asr_train_config"]).parents[2]/"data/token_list/bpe_unigram5000/bpe.model"
    asr.espnet_model_kwargs["bpemodel"]=str(tokenizer.resolve(strict=True))
    asr.enable_gpu=False
    asr.speech2text=asr.load_model()
    trials=[]
    for i,base in enumerate(roster[:4]):
        start,speaker=base["start"],base["speaker"]
        arms={}
        for k,p in roots.items():
            s=indexed[k][speaker,base["file"]]
            wav=p/s["file"]
            if sha256_file(wav)!=s["sha256"]:
                raise ValueError(f"Different GSS samples {wav}")
            text,fallback=recognize_segment(asr,wav)
            arms[k]=dict(wave_sha256=s["sha256"],frames=sf.info(wav).frames,start=s["start"],text=text,fallback=fallback)
        if (arms["time_segment"]["frames"],start)!=(arms["time_switching"]["frames"],arms["time_switching"]["start"]):
            raise ValueError("Time-only beamformer control has different boundaries")
        trials.append(dict(speaker=speaker,start=start,arms=arms))
        print(i,speaker,start,flush=True)
    result=dict(scope="Paired waveform-to-transcript sensitivity; no subset WER or full-meeting cpWER inferred.",
                session=sid,registered_segments=len(roster),segments=trials,torch=torch.__version__,device="cpu",
                asr_archive_sha256=sha,wrapper_sha256=sha256_file(wrapper.__file__),capture_sha256=raw,
                gss_sha256={k:sha256_file(p/"receipt.json") for k,p in roots.items()})
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
