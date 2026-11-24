"""Repeat the original local teacher optimization with deterministic CUDA kernels."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

import torch

from common.file_hash import sha256_file


def train(folder):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Start with CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    sys.argv = ["experiments.mca_reconstructed_teacher", "--output", str(folder)]
    runpy.run_module("experiments.mca_reconstructed_teacher", run_name="__main__")
    info = dict(cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(), core_sha256=sha256_file("experiments/mca_reconstructed_teacher.py"),
                deterministic=torch.are_deterministic_algorithms_enabled(), manifest_sha256=sha256_file(folder/"teacher_manifest.json"))
    (folder/"determinism.json").write_text(json.dumps(info,indent=2)+"\n")


def compare(left, right, dest):
    def checkpoint(folder):
        manifest = json.loads((folder/"teacher_manifest.json").read_text())
        weight = folder/"selected.pt"
        if sha256_file(weight) != manifest["checkpoint_sha256"]:
            raise ValueError("Teacher checksum changed")
        return torch.load(weight,mmap=True,weights_only=True,map_location="cpu")["model"],manifest
    a, x = checkpoint(left)
    b, y = checkpoint(right)
    if (set(a) != set(b) or x["training_recording_ids"] != y["training_recording_ids"]
            or x["warm_start_sha256"] != y["warm_start_sha256"]):
        raise ValueError("Teacher runs do not share architecture and training data")
    differences = {}
    squared = 0.
    count = 0
    for key in a:
        if a[key].dtype != b[key].dtype or a[key].shape != b[key].shape:
            raise ValueError(key)
        count += a[key].numel()
        if not torch.equal(a[key],b[key]):
            delta = (a[key].double()-b[key].double()).flatten()
            differences[key] = delta.abs().max().item()
            squared += torch.dot(delta,delta).item()
    report = dict(left=x["checkpoint_sha256"], right=y["checkpoint_sha256"], tensors=len(a), elements=count,
                  unequal_tensors=len(differences), max_abs=max(differences.values(),default=0.), rmse=(squared/count)**.5,
                  dev_bce=[[r["development"]["BCE"] for r in m["history"]] for m in (x,y)], differences=differences)
    dest.write_text(json.dumps(report,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("train").add_argument("folder",type=Path)
    p = sub.add_parser("compare")
    for name in ("left","right","dest"):
        p.add_argument(name,type=Path)
    args = parser.parse_args()
    if args.action=="train":
        train(args.folder)
    else:
        compare(args.left,args.right,args.dest)


if __name__=="__main__":
    main()
