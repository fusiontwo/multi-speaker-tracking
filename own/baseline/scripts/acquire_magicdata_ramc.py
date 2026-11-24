"""Download the original OpenSLR 123 archive for Beyond DER and index its official splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import time

import requests
from common.file_hash import sha256_file

MIRRORS = (
    # The publisher's ELDA HTTP endpoint also serves byte ranges during
    # interruptions of the HTTPS mirrors. The completed archive is hash-pinned.
    "http://openslr.elda.org/resources/123/MagicData-RAMC.tar.gz",
    "https://openslr.elda.org/resources/123/MagicData-RAMC.tar.gz",
    "https://openslr.trmal.net/resources/123/MagicData-RAMC.tar.gz",
    "https://openslr.magicdatatech.com/resources/123/MagicData-RAMC.tar.gz",
    "https://www.openslr.org/resources/123/MagicData-RAMC.tar.gz",
)
SIZE = 15470673657
ETAG = '"39a1fbef9-5dce8b0c5c27a"'
BLOCK = 8 << 20
# Independently streamed from OpenSLR with the gzip trailer checked in ramc_archive_identity.
ARCHIVE_SHA256 = "65d2ff24cc3cd1312d70a008387abea81fd24aa82ac52b18cd1f8630107dc3e5"
EXTRA_MEMBERS = {"KeywordList/kwlist.txt", "KeywordList/ref_test_kwlist.txt",
                 "KeywordList/ref_dev_kwlist.txt", "DataPartition/test.tsv",
                 "DataPartition/dev.tsv", "DataPartition/train.tsv"}


def fetch(index):
    start = index * BLOCK
    end = min(start + BLOCK, SIZE) - 1
    for attempt in range(2*len(MIRRORS)):
        try:
            url = MIRRORS[attempt % len(MIRRORS)]
            headers = {"Range": f"bytes={start}-{end}", "If-Match": ETAG, "Accept-Encoding": "identity"}
            with requests.get(url, params={"range": start}, headers=headers, timeout=(15, 80), stream=True) as response:
                response.raise_for_status()
                if (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"
                        or response.headers.get("ETag") != ETAG):
                    raise IOError("Unexpected OpenSLR version or range")
                data = response.content
            if len(data) != end - start + 1:
                raise IOError("Incomplete OpenSLR range")
            return data
        except (requests.RequestException, IOError):
            if attempt + 1 == 2*len(MIRRORS):
                raise
            time.sleep(min(2**attempt, 16))


def acquire(root, workers):
    archive = root / "MagicData-RAMC.tar.gz"
    if archive.exists():
        return archive
    partial = archive.with_suffix(".partial")
    ranges = root / "ranges.jsonl"
    known = {}
    if partial.exists() and ranges.exists():
        for line in ranges.read_text().splitlines():
            index, digest = json.loads(line)
            known[index] = digest
    count = (SIZE + BLOCK - 1) // BLOCK
    with partial.open("r+b" if partial.exists() else "w+b") as stream, ranges.open("a") as ledger:
        def receive(index):
            offset = index * BLOCK
            length = min(SIZE - offset, BLOCK)
            if index in known:
                data = os.pread(stream.fileno(), length, offset)
                if len(data) == length and hashlib.sha256(data).hexdigest() == known[index]:
                    return index, None
            data = fetch(index)
            if os.pwrite(stream.fileno(), data, offset) != length:
                raise IOError("Short local archive write")
            return index, hashlib.sha256(data).hexdigest()
        with ThreadPoolExecutor(workers) as pool:
            done = 0
            for base in range(0, count, 8*workers):
                batch = [pool.submit(receive, i) for i in range(base,min(count, base+8*workers))]
                errors = []
                for job in as_completed(batch):
                    try:
                        index, digest = job.result()
                    except (requests.RequestException, IOError) as error:
                        errors.append(error)
                        continue
                    if digest:
                        ledger.write(json.dumps([index, digest]) + "\n")
                        ledger.flush()
                    done += 1
                    if done % 32 == 0:
                        print(done, count, flush=True)
                if errors:
                    raise errors[0]
        stream.flush()
        os.fsync(stream.fileno())
    if partial.stat().st_size != SIZE:
        raise IOError("Incomplete original archive")
    partial.replace(archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    args.directory.mkdir(parents=True, exist_ok=True)
    archive = acquire(args.directory, args.workers)
    if archive.stat().st_size != SIZE or sha256_file(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the independent full OpenSLR acquisition")
    inventory = {}
    with gzip.open(archive, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            name = str(path)
            if (path.is_absolute() or ".." in path.parts or not path.parts
                    or (path.parts[0] != "MDT2021S003" and name not in EXTRA_MEMBERS)):
                raise ValueError(f"Unexpected member: {member.name!r}")
            if name in inventory:
                raise ValueError(f"Duplicate member {name}")
            inventory[name] = {"bytes": member.size}
            if path.suffix.lower() != ".wav":
                dest = args.directory / "metadata" / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tar.extractfile(member).read())
                inventory[name]["sha256"] = sha256_file(dest)
        while compressed.read(1 << 20):
            pass  # Verify the gzip trailer after the tar end marker.
    if not EXTRA_MEMBERS <= inventory.keys():
        raise ValueError("Incomplete published keyword or partition files")
    result = dict(sources=MIRRORS, public_etag=ETAG, bytes=SIZE, archive_sha256=ARCHIVE_SHA256,
                  gzip_crc_verified=True, files=inventory, license="CC BY-NC-ND 4.0")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
