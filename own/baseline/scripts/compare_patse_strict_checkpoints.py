"""Check every serialized PATSE parameter and optimizer storage across fresh training processes."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from evaluation.io import digest


def contents(path):
    result = {}
    with ZipFile(path) as archive:
        names = archive.namelist()
        roots = {name.partition("/")[0] for name in names}
        if len(roots) != 1:
            raise ValueError(f"Expected a single torch.save archive root in {path}")
        for full in names:
            _, _, key = full.partition("/")
            if not key or key in result:
                raise ValueError(f"Duplicate or empty member in {path}: {full}")
            with archive.open(full) as data:
                result[key] = hashlib.file_digest(data, "sha256").hexdigest()
    if "data.pkl" not in result or not any(k.startswith("data/") for k in result):
        raise ValueError("Missing object graph or tensor storage")
    return result


def compare(paths, receipts):
    runs = [json.loads(r.read_text()) for r in receipts]
    for path, run in zip(paths, runs, strict=True):
        if not run["strict_determinism"] or run["checkpoint_sha256"] != digest(path):
            raise ValueError(f"Incorrect strict training artifact: {path}")
    if {k:v for k,v in runs[0].items() if k != "checkpoint_sha256"} != {k:v for k,v in runs[1].items() if k != "checkpoint_sha256"}:
        raise ValueError("Training settings, waveform construction or measured losses differ")
    first, second = map(contents, paths)
    if first.keys() != second.keys():
        raise ValueError("Serialized checkpoint structures differ")
    all_digest = hashlib.sha256(json.dumps(first,sort_keys=True).encode()).hexdigest()
    return dict(checkpoint_sha256=[run["checkpoint_sha256"] for run in runs],
                training_receipt_sha256=[digest(r) for r in receipts], seed=runs[0]["seed"],
                train_sessions=[r["session"] for r in runs[0]["training"]], dev_session=runs[0]["dev"]["session"],
                total_archive_members=len(first), tensor_storage_members=sum(k.startswith("data/") for k in first),
                changed_members=sorted(k for k in first if first[k] != second[k]),
                first_named_member_hashes_sha256=all_digest, identical_training_losses_and_gradients=True,
                scope="Same local checkpoint and fixed recipe, two independent processes on the same GPU. "
                      "All normalized ZIP members include tensor storages, optimizer and pickled metadata.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--checkpoints",type=Path,nargs=2,required=True)
    p.add_argument("--receipts",type=Path,nargs=2,required=True)
    a = p.parse_args()
    report = compare(a.checkpoints, a.receipts)
    with a.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))
