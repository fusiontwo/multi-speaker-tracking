"""Recover native FLAC identities from addressed tar headers inside the official AISHELL-4 train_M gzip."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
import zlib

import numpy as np
import requests

from scripts.acquire_aishell4_individual import OPENSLR
from scripts.acquire_aishell4_training import SIZES

MIB = 1024 ** 2
PART = "train_M"


def from_stored_blocks(data):
    """Restart raw DEFLATE after two literal blocks supply the full 32 KiB history."""
    words = np.ndarray(len(data) - 1, dtype="<u2", buffer=data, strides=(1,))
    # LEN and NLEN are adjacent little-endian 16-bit complements (RFC 1951 §3.2.4).
    candidates = np.flatnonzero(((words[:-2] ^ words[2:]) == 65535) & (words[:-2] >= 4096))
    for index in candidates:
        start = int(index)
        size = int(words[start])
        next_block = start + 4 + size
        if next_block + 5 >= len(data) or data[next_block] != 0:
            continue
        second = int(words[next_block + 1])
        end = next_block + 5 + second
        if (end >= len(data) or size + second < 32768 or
                second ^ int(words[next_block + 3]) != 65535):
            continue
        history = data[start + 4:next_block] + data[next_block + 5:end]
        yield end, history[-32768:]


def streaminfo(header):
    if len(header) < 42 or header[:4] != b"fLaC" or header[4] & 127 or header[5:8] != b"\x00\x00\x22":
        raise ValueError("Missing native FLAC STREAMINFO")
    packed = int.from_bytes(header[18:26], "big")
    sr, channels, bits = packed >> 44, ((packed >> 41) & 7) + 1, ((packed >> 36) & 31) + 1
    samples, md5 = packed & ((1 << 36) - 1), header[26:42].hex()
    if (sr, channels, bits) != (16000, 8, 16) or samples == 0 or int(md5, 16) == 0:
        raise ValueError("Unexpected archive recording format")
    return dict(sample_rate=sr, channels=channels, bits_per_sample=bits, samples=samples, pcm_md5=md5)


def decode_member(data, name, size):
    for index, history in from_stored_blocks(data):
        try:
            decompressor = zlib.decompressobj(-15, zdict=history)
            plain = decompressor.decompress(data[index:], len(data) * 2)
        except zlib.error:
            continue
        offset = plain.find(name.encode() + b"\x00")
        if offset < 0 or offset + 554 > len(plain):
            # Later anchors have less of this same suffix.
            if len(plain) >= len(data[index:]) * .9:
                break
            continue
        header = plain[offset:offset + 512]
        member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        if member.name != name or not member.isfile() or member.size != size:
            raise ValueError("Wrong original tar entry")
        return dict(tar_header_sha256=hashlib.sha256(header).hexdigest(),
                    flac_streaminfo=streaminfo(plain[offset + 512:offset + 554]),
                    compressed_restart=index, decompressed_member_offset=offset)
    raise ValueError(f"No matching tar member in this window: {name}")


def fetch_range(url, start, end, total, cache):
    if cache.exists():
        return cache.read_bytes()
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, stream=True, timeout=(20, 150)) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
            raise ValueError("Changed archive or unbounded response")
        data = response.raw.read(end - start + 2)
    if len(data) != end - start + 1:
        raise ValueError("Incorrect range length")
    temp = cache.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(cache)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "cache", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--mirror", choices=OPENSLR, default="magicdata")
    parser.add_argument("--radius-mib", type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(args.catalog.read_text())
    cohort = sorted((sid, row) for sid, row in catalog.items() if row["path"].startswith(PART + "/wav/"))
    if len(cohort) != 108 or [i for i, (_, row) in enumerate(cohort) if not row["author_lfs"]] != list(range(100, 108)):
        raise ValueError("Unexpected publisher roster")
    total = SIZES[PART]
    url = OPENSLR[args.mirror] + "/" + PART + ".tar.gz"
    radius = args.radius_mib * MIB
    def locate(index):
        sid, row = cohort[index]
        approx = total - sum(entry["bytes"] for _, entry in cohort[index:])
        start, end = approx - radius, min(total - 1, approx + radius)
        data = fetch_range(url, start, end, total, args.cache / f"{args.mirror}_{start}_{end}.bin")
        proof = decode_member(data, row["path"], row["bytes"])
        print(sid, proof["flac_streaminfo"]["samples"], flush=True)
        return sid, dict(name=row["path"], member_bytes=row["bytes"], range_start=start, range_end=end,
                         range_sha256=hashlib.sha256(data).hexdigest(), **proof)
    with ThreadPoolExecutor(4) as pool:
        recordings = dict(pool.map(locate, range(100, 108)))
    result = dict(url=url, archive_bytes=total, catalog_sha256=hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
                  original_tar_headers=8, verified_whole_archive_crc=False, recordings=recordings)
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    main()
