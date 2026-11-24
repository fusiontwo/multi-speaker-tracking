"""Build a paired train/dev experiment using only conversation participants registered by RAMC."""
import argparse
from collections import Counter
import json
from pathlib import Path

from evaluation.io import digest, read_jsonl, write_jsonl


def prepare(manifest, archive, directory):
    root = Path("data_external/magicdata_ramc")
    source = json.loads(archive.read_text())
    registry = root/"metadata/MDT2021S003/SPKINFO.txt"
    if not source["gzip_crc_verified"] or digest(registry) != source["files"]["MDT2021S003/SPKINFO.txt"]["sha256"]:
        raise ValueError("Unverified original speaker registry")
    people = {line.split("\t")[1] for line in registry.read_text().splitlines()[1:]}
    if "G00000000" in people:
        raise ValueError("The reserved event code appears in the speaker inventory")
    rows = read_jsonl(manifest)
    records = {}
    for r in rows:
        if r["split"] not in {"train","dev"}:
            raise ValueError("Unexpected evaluation data in the training comparison")
        if r["dataset"] != "magicdata-ramc":
            continue
        original = r["utterances"]
        human = [u for u in original if u["speaker"] in people]
        events = [u for u in original if u["speaker"] not in people]
        speakers = sorted({u["speaker"] for u in human})
        if (len(speakers) != 2 or r["session"] in records or any(e["speaker"] != "G00000000" for e in events)):
            raise ValueError(f"Unexpected conversation participants: {r['session']}")
        records[r["session"]] = dict(split=r["split"],people=speakers,turns=len(human),
                                     removed_events=len(events),sum_event_seconds=sum(u["end"]-u["start"] for u in events))
        r["utterances"] = human
    if Counter(r["split"] for r in records.values()) != {"train":289,"dev":19}:
        raise ValueError("Incomplete original RAMC training or development partition")
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/"train_dev.jsonl"
    write_jsonl(path,rows)
    return dict(source_manifest_sha256=digest(manifest),registry_sha256=digest(registry),
                original_archive_receipt_sha256=digest(archive),manifest_sha256=digest(path),
                retained_sessions=len(rows),removed_label="G00000000",ramc=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","archive","directory"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=prepare(a.manifest,a.archive,a.directory)
    (a.directory/"supervision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["retained_sessions"],len(result["ramc"]),flush=True)
