"""Recover a full original NOTSOFAR training shard and validate previously sampled ranges."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import time

import requests

from common.file_hash import sha256_file
from scripts.acquire_notsofar_simulation_crops import REV, INFO, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    args = parser.parse_args()
    path = f"css-datasets/v1.5/1000hrs/{args.split}/dataset-000000.tar"
    tree = [row for page in (1, 2) for row in
            json.loads((INFO / f"notsofar_sim1000_tree_page{page}.json").read_text())["data"]]
    item = next(x for x in tree if x["path"] == path)
    url = f"https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/{REV}/{path}"
    upstream = requests.head(url, timeout=30)
    upstream.raise_for_status()
    if upstream.headers.get("x-linked-etag", "").strip('"') != item["lfs"]["oid"]:
        raise ValueError("Live and pinned upstream LFS identities differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    if not args.output.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        while offset < item["size"]:
            stop = min(offset + (32 << 20), item["size"]) - 1
            for attempt in range(6):
                try:
                    r = requests.get(url, headers={"Range": f"bytes={offset}-{stop}"},
                                     params={"start": offset, "end": stop}, timeout=(30, 90))
                    r.raise_for_status()
                    if (r.status_code != 206 or len(r.content) != stop - offset + 1 or
                            r.headers.get("Content-Range") != f"bytes {offset}-{stop}/{item['size']}"):
                        raise IOError("Unexpected shard byte range")
                    with partial.open("ab") as f:
                        f.write(r.content)
                    offset = stop + 1
                    print("bytes", offset, flush=True)
                    break
                except (requests.RequestException, IOError):
                    if attempt == 5:
                        raise
                    time.sleep(2 ** attempt)
        if sha256_file(partial) != item["lfs"]["oid"]:
            raise ValueError("Downloaded shard differs from LFS")
        partial.replace(args.output)
    if args.output.stat().st_size != item["size"] or sha256_file(args.output) != item["lfs"]["oid"]:
        raise ValueError("Local shard mismatch")
    with tarfile.open(args.output) as archive:
        roster = json.load(archive.extractfile("utterances.map"))
        members = set(archive.getnames())
        for name in roster:
            if name + ".json" not in members or name + ".mixture" not in members:
                raise ValueError(f"Missing data for {name}")
    ranges = []
    old = json.loads((ROOT / "receipt.json").read_text())
    with args.output.open("rb") as f:
        for row in old["records"]:
            if row["shard"] != path:
                continue
            for col, span in row["byte_ranges"].items():
                f.seek(span["first_inclusive"])
                data = f.read(span["last_inclusive"] + 1 - span["first_inclusive"])
                if hashlib.sha256(data).hexdigest() != span["sha256"]:
                    raise ValueError(f"Prior crop differs for {col}")
                ranges.append({"source": row["source"], "field": col, **span})
    report = {"source": url, "path": str(args.output), "sha256": item["lfs"]["oid"], "bytes": item["size"],
              "recordings": len(roster), "source_hours": sum(roster.values()) / (16000 * 3600),
              "matching_local_ranges": ranges}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")
    print(len(roster), "original recordings,", len(ranges), "matched crop ranges", flush=True)


if __name__ == "__main__":
    main()
