"""Pool the fixed development roster by corpus after one epoch of joint training."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evaluation.io import digest, read_jsonl


def pool(rows):
    keys = ("reference_speaker_seconds", "miss_seconds", "false_alarm_seconds", "confusion_seconds")
    seconds = {k: math.fsum(r[k] for r in rows) for k in keys}
    return dict(recordings=len(rows), seconds=seconds,
                DER_percent=100 * sum(seconds[k] for k in keys[1:]) / seconds[keys[0]],
                estimated_counts=dict(Counter(r["estimated_count"] for r in rows)),
                exact=sum(r["estimated_count"] == r["reference_count"] for r in rows))


def score(folder):
    files = ["validation_001.json", "provenance.json", "training.jsonl",
             "epoch_001.pt", "feature_evidence.json", "validation_index.json"]
    rows = json.loads((folder/files[0]).read_text())
    provenance = json.loads((folder/files[1]).read_text())
    train = read_jsonl(folder/files[2])[0]
    index = json.loads((folder/files[5]).read_text())
    ids = {r["dataset"] + ":" + r["session"] for r in rows}
    if (train["epoch"] != 1 or ids != set(provenance["dev_groups"]) or len(rows) != len(ids)
            or ids.intersection(provenance["train_groups"])):
        raise ValueError("Wrong development roster")
    all_domains = pool(rows)
    der = all_domains["DER_percent"] / 100
    registered = [r for r in index if Path(r["path"]).name == "epoch_001.pt"]
    if (len(registered) != 1 or registered[0]["count_mode"] != "estimated"
            or not all(math.isclose(value, der, rel_tol=1e-12)
                       for value in (train["validation_der"], registered[0]["der"]))):
        raise ValueError("Pooled development score differs from training")
    return dict(epoch=1, updates=train["steps"], training=len(provenance["train_groups"]),
                initialization_sha256=provenance["initialization_sha256"], all_domains=all_domains,
                by_corpus={d: pool([r for r in rows if r["dataset"] == d]) for d in provenance["datasets"]},
                files_sha256={f: digest(folder/f) for f in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = score(args.folder)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["training"], receipt["updates"], receipt["all_domains"], receipt["by_corpus"])
