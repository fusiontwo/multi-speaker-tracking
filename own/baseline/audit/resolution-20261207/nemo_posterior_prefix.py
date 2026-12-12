"""Locate the first differing emitted frame in ordinary, independently saved streaming states."""
import hashlib
import json
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
root = here.parents[1]


def read_state(side):
    path = root/".artifacts/outputs/nemo-joint-precision-control"/side/"stream.pt"
    # The writer atomically replaces stream.pt. The open descriptor pins exactly one update.
    with path.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=False)
    assert state["binding"]["side"] == side
    tensor = state["result"][1]
    committed = state["updates"]
    meta = json.loads((here/"nemo-full"/side/"steps"/f"{committed:05d}.json").read_bytes())
    ids = json.loads((here/"nemo-stream"/side/"trace.json").read_bytes())["ids"]
    for uid, row in zip(ids,tensor,strict=True):
        raw = row.contiguous().view(torch.uint8).numpy()
        assert hashlib.sha256(raw).hexdigest() == meta["posterior"][uid]["sha256"]
    return tensor, committed, ids


def compare():
    a, step_a, ids = read_state("A")
    b, step_b, ids_b = read_state("B")
    assert ids == ids_b and a.shape[0] == b.shape[0] == 16 and a.shape[2] == b.shape[2] == 8
    width = a.shape[1] // step_a
    assert a.shape[1] == width*step_a and b.shape[1] == width*step_b and width == 24
    n = width*min(step_a,step_b)
    a,b = a[:,:n].float(),b[:,:n].float()
    result = []
    for uid,x,y in zip(ids,a,b,strict=True):
        delta = (x-y).abs()
        locations = (delta != 0).nonzero()
        if len(locations):
            t,k = locations[0].tolist()
            first = dict(frame=t,update=t//width+1,slot=k,a=float(x[t,k]),b=float(y[t,k]))
        else:
            first = None
        result.append(dict(uid=uid,first=first,unequal_elements=len(locations),
                           max_abs=float(delta.max()),threshold_crossings=int(((x>.5)!=(y>.5)).sum())))
    return dict(checkpoint_updates=[step_a,step_b],common_frames=n,frames_per_update=width,meetings=result)


if __name__ == "__main__":
    report = compare()
    path = here/"nemo-full"/f"prefix-{min(report['checkpoint_updates']):05d}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
