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
    result["incoming_state_unequal"] = [k for k in a["initial"]["streaming_state"]
        if a["initial"]["streaming_state"][k] != b["initial"]["streaming_state"][k]]
    result["prior_posterior_equal"] = a["initial"]["total_preds"] == b["initial"]["total_preds"]
    result["unequal_module_outputs"] = sum(x["output"] != y["output"] for x,y in zip(a["calls"],b["calls"],strict=True))
    (here/"nemo-second/comparison.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__ == "__main__":
    compare()
