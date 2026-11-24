"""Compare the local GSS center rule with the authors' sample-to-frame activity routine on the full LibriCSS roster."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from baselines.spatiospectral_diarization.paper_libricss import local_paths
from evaluation.io import digest, read_jsonl
from evaluation.rebuild.benchmark import registered_ids


def compare(manifest, activity):
    local_paths()
    import paderbox as pb
    from spatiospectral_diarization.spatial_diarization import utils

    audio = {r["session"]:Path(r["recordings"][0]["audio_paths"][0]) for r in read_jsonl(manifest) if r["dataset"]=="libricss"}
    if set(audio)!=registered_ids("libricss") or len(audio)!=60:
        raise ValueError("Incomplete original audio roster")
    sessions={}
    for sid, wav in sorted(audio.items()):
        receipt = json.loads((activity/sid/"receipt.json").read_text())
        mask = activity/sid/"diarization_estimates_mm_libricss.rttm"
        if digest(mask)!=receipt["rttm_sha256"][mask.name] or digest(wav)!=receipt["audio_sha256"]:
            raise ValueError("Unmatched source recording and author output")
        info = sf.info(wav)
        if info.channels!=7 or info.samplerate!=16000:
            raise ValueError("Unexpected waveform")
        frame_starts = np.arange(0,info.frames-1023,256)
        centers = (frame_starts+512)/16000
        turns = [r.split() for r in mask.read_text().splitlines() if r.strip()]
        intervals = pb.array.interval.rttm.from_rttm_str(mask.read_text(), shape=(info.frames,))[sid]
        per_speaker={}
        for speaker, sample_activity in intervals.items():
            center = np.zeros(len(centers),dtype=bool)
            for r in turns:
                if r[7]==speaker:
                    lo=float(r[3])
                    center |= (centers>=lo)&(centers<lo+float(r[4]))
            source = utils.convert_to_frame_wise_activities(np.asarray(sample_activity),frame_size=1024,frame_shift=256)
            lost = np.flatnonzero(center & ~source)
            added = np.flatnonzero(source & ~center)
            per_speaker[speaker] = dict(window_count=len(center),center_only=lost.tolist(),upstream_only=added.tolist(),
                                        center_active=int(center.sum()),upstream_active=int(source.sum()))
        sessions[sid] = dict(mask_sha256=digest(mask),source_audio_sha256=receipt["audio_sha256"],speakers=per_speaker)
    cases=[r for entry in sessions.values() for r in entry["speakers"].values()]
    return dict(recordings=len(sessions),meetings_with_changes=sum(any(r["center_only"] or r["upstream_only"] for r in v["speakers"].values()) for v in sessions.values()),
                frames_checked=sum(r["window_count"] for r in cases),center_only=sum(len(r["center_only"]) for r in cases),
                upstream_only=sum(len(r["upstream_only"]) for r in cases),center_active=sum(r["center_active"] for r in cases),
                upstream_active=sum(r["upstream_active"] for r in cases), authors_activity_source_sha256=digest(utils.__file__),
                meetings=sessions,scope="Compare two sample-to-frame conventions at the separation input; "
                "the per-frame GSS masks used by the authors for their published cpWER are unavailable.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","activity","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    result=compare(args.manifest,args.activity)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print({k:v for k,v in result.items() if k!="meetings"})
