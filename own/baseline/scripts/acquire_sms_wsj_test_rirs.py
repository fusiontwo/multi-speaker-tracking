"""Acquire all 1,332 evaluation rooms from the original split Zenodo gzip archive."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import time

import requests

from common.file_hash import sha256_file

RECORD = "https://zenodo.org/api/records/3517889"
ROOMS = 1332
SOURCES = 4
BLOCK = 4 << 20


def fetch_block(item, start):
    stop = min(start + BLOCK, item["size"]) - 1
    for attempt in range(6):
        try:
            response = requests.get(item["links"]["self"], params={"start": start, "end": stop},
                                    headers={"Range": f"bytes={start}-{stop}"}, timeout=(20, 120))
            response.raise_for_status()
            if (response.status_code != 206 or
                    response.headers.get("Content-Range") != f"bytes {start}-{stop}/{item['size']}" or
                    len(response.content) != stop - start + 1):
                raise IOError("Unexpected Zenodo byte range")
            return response.content
        except (requests.RequestException, IOError):
            if attempt == 5:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))


def blocks(item, checksums, workers):
    md5 = hashlib.md5()
    starts = iter(range(0, item["size"], BLOCK))
    with ThreadPoolExecutor(workers) as pool:
        queue = deque()
        for _ in range(workers):
            if (offset := next(starts, None)) is not None:
                queue.append(pool.submit(fetch_block, item, offset))
        total = 0
        while queue:
            data = queue.popleft().result()
            if (offset := next(starts, None)) is not None:
                queue.append(pool.submit(fetch_block, item, offset))
            md5.update(data)
            total += len(data)
            if total == BLOCK or total % (64 << 20) == 0:
                print(item["key"], total, flush=True)
            yield data
    if total != item["size"] or "md5:" + md5.hexdigest() != item["checksum"]:
        raise ValueError(f"Original archive checksum mismatch in {item['key']}")
    checksums[item["key"]] = {"bytes": total, "md5": md5.hexdigest()}


class ArchiveStream(io.RawIOBase):
    def __init__(self, items, workers):
        self.workers = workers
        self.items = iter(items)
        self.part = iter(())
        self.buffer = memoryview(b"")
        self.checksums = {}

    def readable(self):
        return True

    def readinto(self, dest):
        while not self.buffer:
            data = next(self.part, None)
            if data is None:
                item = next(self.items, None)
                if item is None:
                    return 0
                self.part = blocks(item, self.checksums, self.workers)
            else:
                self.buffer = memoryview(data)
        size = min(len(self.buffer), len(dest))
        dest[:size] = self.buffer[:size]
        self.buffer = self.buffer[size:]
        return size

    def verify_current_part(self):
        for _ in self.part:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one download worker is required")
    metadata = requests.get(RECORD, timeout=35)
    metadata.raise_for_status()
    items = sorted(metadata.json()["files"], key=lambda x: x["key"])
    if [i["key"] for i in items] != ["sms_wsj.tar.gz.parta" + c for c in "abcde"]:
        raise ValueError("Unexpected split archive")
    stream = ArchiveStream(items, args.workers)
    digests = {}
    with tarfile.open(mode="r|gz", fileobj=io.BufferedReader(stream, 1 << 20), bufsize=1 << 20) as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            match = re.fullmatch(r"test_eval92/(\d+)/h_([0-3])\.wav", name)
            if not match or not member.isfile():
                continue
            if int(match[1]) >= ROOMS or name in digests:
                raise ValueError(f"Unexpected test member {name}")
            data = archive.extractfile(member).read()
            if len(data) != member.size or data[:4] != b"RIFF":
                raise ValueError(f"Invalid RIR {name}")
            sha = hashlib.sha256(data).hexdigest()
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if sha256_file(path) != sha:
                    raise ValueError(f"Local RIR differs from upstream: {path}")
            else:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
            digests[name] = sha
            if len(digests) % 256 == 0:
                print("test_eval92", len(digests), flush=True)
            if len(digests) == ROOMS * SOURCES:
                break
    if len(digests) != ROOMS * SOURCES:
        raise ValueError(f"Only {len(digests)} evaluation RIRs")
    stream.verify_current_part()
    report = {"record": RECORD, "archive_parts_verified": stream.checksums, "rooms": ROOMS,
              "rirs_per_room": SOURCES, "directory": str(args.output), "sha256": digests}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")
    print("Verified", len(digests), "test RIRs", flush=True)


if __name__ == "__main__":
    main()
