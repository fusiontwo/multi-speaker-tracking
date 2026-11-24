"""Require equality of all tensors and training losses in a continuous and a resumed RPNSD run."""
import argparse
import json
from pathlib import Path

import torch

from common.file_hash import sha256_file


def compare(left, right):
    states = [torch.load(p/"adapted.pth",map_location="cpu",weights_only=True) for p in (left,right)]
    if states[0]["policy"]!=states[1]["policy"] or states[0]["steps"]!=states[1]["steps"]:
        raise ValueError("Different source, optimizer protocol or number of updates")
    def registry(root):
        records={}
        for path in sorted(root.glob("updates_*_*.json")):
            for row in json.loads(path.read_text())["observations"]:
                if row["step"] in records:
                    raise ValueError("Duplicate update")
                records[row["step"]]=row
        return records
    before,after=registry(left),registry(right)
    if before!=after or set(before)!=set(range(1,states[0]["steps"]+1)):
        raise ValueError("Different source windows, objectives or gradients")
    def equal(a,b):
        if torch.is_tensor(a):
            return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
        if isinstance(a,(list,tuple)):
            return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    if not equal(states[0],states[1]):
        raise ValueError("Model, optimizer or sampler state diverged")
    return dict(steps=len(before),equal_network_tensors=len(states[0]["model"]),
                equal_optimizer_states=len(states[0]["optimizer"]["state"]),observations=before,
                protocol=states[0]["policy"],files={p.name:sha256_file(p/"adapted.pth") for p in (left,right)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("left","right","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(compare(a.left,a.right),indent=2)+"\n")
