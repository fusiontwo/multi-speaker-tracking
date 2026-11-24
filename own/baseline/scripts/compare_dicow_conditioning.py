"""Compare the actual decoder's BF16 STNO conditioning and independently rasterize every AMI activity track."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baselines.dicow.run import conditioning_masks, serialized_diarization
from common.file_hash import sha256_file


def rasterize(intervals, speakers, samples, padded):
    activity = []
    for speaker in speakers:
        wave = np.zeros(padded, dtype=np.uint8)
        for row in intervals:
            if str(row["speaker"]) == speaker:
                a,b = (int(round(row[t]*16000)) for t in ("start","end"))
                wave[max(0,a):min(samples,b)] = 1
        activity.append(wave.reshape(-1,320).sum(1,dtype=np.uint16).astype(np.float32)/320)
    activity = np.stack(activity)
    silence = np.prod(1-activity,axis=0)
    rows = []
    for i, own in enumerate(activity):
        other_silent = np.prod(1-np.delete(activity,i,axis=0),axis=0)
        own_only = own*other_silent
        rows.append(np.stack([silence,own_only,(1-own)*(1-other_silent),own-own_only]))
    return np.stack(rows)


def score(roster, dirs, weights):
    config = weights/"preprocessor_config.json"
    frontend = json.loads(config.read_text())
    if (frontend["n_samples"],frontend["hop_length"],frontend["sampling_rate"]) != (480000,160,16000):
        raise ValueError("Changed feature padding or STNO grid")
    result = {}
    for meeting in json.loads(roster.read_text()):
        sid = meeting["session"]
        samples = meeting["frames"]
        padded = ((samples+479999)//480000)*480000
        conditions, names, pairs = [], [], []
        for directory in dirs:
            path = directory/(sid+".json")
            source = json.loads(path.read_text())
            if source["audio_sha256"] not in {meeting["local_sha256"],meeting["original_sha256"]}:
                raise ValueError(f"Wrong AMI audio for {sid}")
            intervals = serialized_diarization(source["segments"])
            speakers, masks = conditioning_masks(intervals,padded//320,samples,True)
            m = torch.stack(masks)
            independent = rasterize(intervals,speakers,samples,padded)
            if not np.array_equal(m.numpy(), independent):
                if not np.array_equal(m.to(torch.bfloat16).float().numpy(),torch.from_numpy(independent).to(torch.bfloat16).float().numpy()):
                    raise ValueError(f"Independent sample-resolution STNO disagrees at decoder precision for {sid}")
            bits = m.to(torch.bfloat16).view(torch.int16).numpy()
            pairs.append(bits)
            names.append(speakers)
            conditions.append(dict(input_sha256=sha256_file(path), decoder_mask_sha256=hashlib.sha256(bits.tobytes()).hexdigest(),
                                   independent_max_abs_fp32=float(abs(m.numpy()-independent).max()),
                                   independent_matches_at_decoder_precision=True))
        if names[0] != names[1]:
            raise ValueError("Speaker order differs: requires full new decode")
        changed = (pairs[0]!=pairs[1])
        frames = np.flatnonzero(changed.any(axis=(0,1)))
        result[sid] = dict(shape=pairs[0].shape, speakers=names[0], changed_cells=int(changed.sum()),
                           changed_frame_indices=frames.tolist(), changed_time_frames=len(frames), conditions=conditions)
    if len(result)!=16:
        raise ValueError("Incomplete AMI")
    return dict(meetings=result, changed_meetings=[s for s,v in result.items() if v["changed_cells"]],
                roster_sha256=sha256_file(roster), preprocessor_sha256=sha256_file(config), period_seconds=.02,
                implementation_sha256=sha256_file(Path("baselines/dicow/run.py")),
                scope="Decoder mask comparison before ASR, native 30s padding and BF16 cast; one time frame may affect many decoder steps.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("roster","old","release","weights","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    report=score(a.roster,(a.old,a.release),a.weights)
    with a.output.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print({s:(r["changed_cells"],r["changed_time_frames"]) for s,r in report["meetings"].items()})
