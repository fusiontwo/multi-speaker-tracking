"""Compare the two installations' native and controlled outputs for the same 16 full AMI meetings."""
import hashlib
import json
import argparse
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(stable=False):
    original = [root / f".artifacts/outputs/nemo-official-{stack}-sdm-0.32" for stack in ("cu13","cu12")]
    controls = [here / ("nemo-stable-full" if stable else "nemo-full") / side for side in ("A","B")]
    baseline = read(here / "nemo-stream/A/trace.json")["ids"]
    assert len(baseline) == 16 and baseline == read(here / "nemo-stream/B/trace.json")["ids"]
    scores = {}
    for label, folders in (("native",original), ("stable_kernels" if stable else "joint_precision",controls)):
        for side, folder in zip(("A","B"),folders,strict=True):
            data = read(folder / "score.json")
            assert data["recordings"] == 16
            scores[label + "_" + side] = data
    post = [read(d / "posterior.json") for d in controls]
    assert post[0]["updates"] == post[1]["updates"]
    assert all(set(x["recordings"]) == set(baseline) for x in post)
    individual = []
    for uid in baseline:
        native_a, native_b, controlled_a, controlled_b = [
            digest(d / "rttm" / (uid + ".rttm")) for d in original + controls]
        individual.append(dict(id=uid, native_rttm=[native_a,native_b], controlled_rttm=[controlled_a,controlled_b],
            native_equal=native_a==native_b, controlled_equal=controlled_a==controlled_b,
            controlled_posterior=[x["recordings"][uid] for x in post],
            posterior_equal=post[0]["recordings"][uid]==post[1]["recordings"][uid]))
    stages = []
    common = {p.name for p in (controls[0]/"steps").glob("*.json")} & {p.name for p in (controls[1]/"steps").glob("*.json")}
    for checkpoint in sorted(common):
        a,b = [read(d/"steps"/checkpoint) for d in controls]
        assert a["updates"] == b["updates"] and a["state"].keys() == b["state"].keys()
        stages.append(dict(updates=a["updates"],input_equal=a["input_sha256"]==b["input_sha256"],
            unequal_state=[k for k in a["state"] if a["state"][k]!=b["state"][k]],
            unequal_posterior=[uid for uid in baseline if a["posterior"][uid]!=b["posterior"][uid]]))
    counts = {key:sum(row[key] for row in individual) for key in ("native_equal","controlled_equal","posterior_equal")}
    return dict(condition="AMI SDM latency 0.32, 16 GB compatible batching, same physical GPU",
        registered_reference_DER_percent=12.95, scores=scores, updates=post[0]["updates"],
        meeting_counts=counts, meetings=individual, common_checkpoints=stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable", action="store_true")
    stable = parser.parse_args().stable
    output = here / ("nemo-stable-full-comparison.json" if stable else "nemo-full-comparison.json")
    pending = output.with_suffix(".pending")
    pending.write_text(json.dumps(main(stable),indent=1)+"\n")
    pending.replace(output)
