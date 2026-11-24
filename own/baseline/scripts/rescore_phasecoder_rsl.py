"""Apply both predeclared RSL source-count conventions and both metric reducers."""
import argparse
import json
from pathlib import Path

import numpy as np

from common.file_hash import sha256_file

PROTOCOL = Path("docs/reproduction/phasecoder_rsl_scoring.json")


def metrics(counts):
    frames = sum(v["frames"] for v in counts)
    defined = sum(v["defined"] for v in counts)
    if min(defined,frames) <= 0:
        raise ValueError("No scored angles")
    return dict(acc10_percent=100*sum(v["correct"] for v in counts)/frames,
                mae_degrees=sum(v["error_sum"] for v in counts)/defined)


def score(work, evidence):
    replay = json.loads(evidence.read_text())
    if len(replay["inputs"]) != replay["recordings"] or replay["recordings"] != 80:
        raise ValueError("Incomplete RSL cohort")
    result = {}
    for gain in ("raw","common_peak"):
        by_rule = {"model_argmax": {}, "one_direction_from_vad": {}}
        for name, r in sorted(replay["inputs"].items()):
            folder = work/Path(name).stem
            receipt = json.loads((folder/"complete.json").read_text())
            path = folder/(gain+".npz")
            if receipt["input_sha256"] != r["original_sha256"] or sha256_file(path) != r["repeat"][gain]:
                raise ValueError("Changed RSL input or prediction")
            with np.load(path) as data:
                active = data["vad_fraction"] >= .5
                heads = data["azimuth"][active]
            if not len(heads) or heads.shape[1] != 38 or not np.isfinite(heads).all():
                raise ValueError("Invalid native azimuth scores")
            for rule, indices in (("model_argmax",heads.argmax(1)),("one_direction_from_vad",heads[:,:37].argmax(1))):
                angles = -180 + 10*indices[indices != 37]
                errors = abs((angles-receipt["azimuth_deg"]+180)%360-180)
                by_rule[rule][name] = dict(frames=len(indices),defined=len(errors),correct=int(np.sum(errors<=10)),
                                           error_sum=int(errors.sum()))
        for rule, per_file in by_rule.items():
            rows = list(per_file.values())
            pooled = metrics(rows)
            individual = [metrics([s]) for s in rows]
            macro = {k:float(np.mean([m[k] for m in individual])) for k in pooled}
            if rule == "model_argmax":
                prior, = [p for p in replay["profiles"] if p["profile"] == gain]
                expected = [100*prior["signed_accuracy10"],prior["signed_conditional_MAE_deg"]]
                if not np.allclose(list(pooled.values()), expected, rtol=0,atol=1e-12):
                    raise ValueError("Unchanged decision fails original pooled score")
            result[gain+"/"+rule] = dict(pooled=pooled, recording_macro=macro, recording_counts=per_file)
    return dict(conditions=result, recordings=replay["recordings"], protocol_sha256=sha256_file(PROTOCOL),
                replay_sha256=sha256_file(evidence), checkpoint_sha256=replay["checkpoint_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work","replay","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    report = score(a.work,a.replay)
    with a.output.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print(json.dumps({k:{m:v[m] for m in ("pooled","recording_macro")} for k,v in report["conditions"].items()}))
