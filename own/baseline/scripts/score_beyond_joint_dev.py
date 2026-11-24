"""Pool the fixed development roster by corpus at a retained joint-training epoch."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evaluation.io import digest, read_jsonl


def pool(rows):
    keys = ("reference_speaker_seconds", "miss_seconds", "false_alarm_seconds", "confusion_seconds")
    seconds = {k: math.fsum(r[k] for r in rows) for k in keys}
    if rows and seconds[keys[0]] <= 0:
        raise ValueError("Development recordings have no scored speech")
    return dict(recordings=len(rows), seconds=seconds,
                DER_percent=100 * sum(seconds[k] for k in keys[1:]) / seconds[keys[0]] if rows else None,
                estimated_counts=dict(Counter(r["estimated_count"] for r in rows)),
                exact=sum(r["estimated_count"] == r["reference_count"] for r in rows))


def count_group(rows):
    summary = pool(rows)
    bias = [r["estimated_count"]-r["reference_count"] for r in rows]
    speakers = sum(r["reference_count"] for r in rows)
    if any(r["JER"] is None or not 0 <= r["JER"] <= 1 for r in rows):
        raise ValueError("Missing speaker-overlap score for a nonempty reference")
    summary.update(within_one=sum(abs(e)<=1 for e in bias),
                   signed_count_bias=math.fsum(bias)/len(rows) if rows else None,
                   reference_speakers=speakers,
                   JER_percent=100*math.fsum(r["JER"]*r["reference_count"] for r in rows)/speakers if rows else None)
    return summary


def score(folder, count_groups=False, epoch=1):
    checkpoint = f"epoch_{epoch:03}.pt"
    validation = f"validation_{epoch:03}.json"
    files = [validation, "provenance.json", "training.jsonl", checkpoint, "validation_index.json"]
    rows = json.loads((folder/validation).read_text())
    provenance = json.loads((folder/"provenance.json").read_text())
    if "batch_statistics" not in provenance:  # Cached training records separate feature identities.
        files.append("feature_evidence.json")
    training = [r for r in read_jsonl(folder/"training.jsonl") if r["epoch"] == epoch]
    if len(training) != 1:
        raise ValueError("Expected exactly one training record for the requested epoch")
    train = training[0]
    index = json.loads((folder/"validation_index.json").read_text())
    ids = {r["dataset"] + ":" + r["session"] for r in rows}
    if (not ids or ids != set(provenance["dev_groups"]) or len(rows) != len(ids)
            or ids.intersection(provenance["train_groups"])):
        raise ValueError("Wrong development roster")
    all_domains = pool(rows)
    der = all_domains["DER_percent"] / 100
    registered = [r for r in index if Path(r["path"]).name == checkpoint]
    if (len(registered) != 1 or registered[0]["count_mode"] != "estimated"
            or not all(math.isclose(value, der, rel_tol=1e-12)
                       for value in (train["validation_der"], registered[0]["der"]))):
        raise ValueError("Pooled development score differs from training")
    result = dict(epoch=epoch, updates=train["steps"], training=len(provenance["train_groups"]),
                initialization_sha256=provenance["initialization_sha256"], all_domains=all_domains,
                by_corpus={d: pool([r for r in rows if r["dataset"] == d]) for d in provenance["datasets"]},
                files_sha256={f: digest(folder/f) for f in files})
    if count_groups:
        result["by_reference_count"] = {
            "1_to_8":count_group([r for r in rows if 1<=r["reference_count"]<=8]),
            "5_to_8":count_group([r for r in rows if 5<=r["reference_count"]<=8])}
        result["count_group_protocol"] = ("Development only. Counts use the first-stop estimate. "
            "JER averages reference speakers' assigned interval Jaccard errors over recordings. "
            "DER uses pooled speaker time, includes overlap and has zero collar.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count-groups", action="store_true")
    parser.add_argument("--epoch", type=int, default=1)
    args = parser.parse_args()
    receipt = score(args.folder,args.count_groups,args.epoch)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["training"], receipt["updates"], receipt["all_domains"], receipt["by_corpus"])
