"""Bind the two-update replay to the naturally emitted posterior before comparing operators."""
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"completion-20261203/nemotron"))
import first_chunk as trace


def compare():
    controls = json.loads((here/"nemo-full/prefix-04096.json").read_bytes())
    a,b = [json.loads((here/"nemo-second"/s/"trace.json").read_bytes()) for s in "AB"]
    for record,side in zip((a,b),"AB",strict=True):
        assert record["streaming_update"] == 2
        pred = np.load(here/"nemo-second"/side/"posterior.npy")
        first = np.load(here/"nemo-stream"/side/"posterior.npy")
        np.testing.assert_array_equal(pred[:,:24],first)
        for idx,meeting in enumerate(controls["meetings"]):
            assert record["ids"][idx] == meeting["uid"] and meeting["first"]["update"] == 2
            sample = meeting["first"]
            assert pred[idx,sample["frame"],sample["slot"]] == sample[side.lower()]
    result = trace.compare(a,b)
    states = [r["initial"]["streaming_state"] for r in (a,b)]
    files = [here/"nemo-linear-cache"/s/"incoming-2.json" for s in "AB"]
    if not all(states) and all(p.exists() for p in files):
        states = [json.loads(p.read_bytes()) for p in files]
        result["incoming_state_source"] = [str(p.relative_to(here)) for p in files]
    result["incoming_state_fields_measured"] = sorted(states[0])
    assert states[0].keys() == states[1].keys()
    result["incoming_state_unequal"] = [k for k in states[0] if states[0][k]!=states[1][k]] if all(states) else None
    result["prior_posterior_equal"] = a["initial"]["total_preds"] == b["initial"]["total_preds"]
    result["unequal_module_outputs"] = sum(x["output"] != y["output"] for x,y in zip(a["calls"],b["calls"],strict=True))
    (here/"nemo-second/comparison.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__ == "__main__":
    compare()
