"""Losslessly store the calibrated channels consumed by the fixed-layout B512 trainer."""

import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def content_hash(rooms):
    h = hashlib.sha256()
    for rid, xyz, src, filters in rooms:
        for arr in (np.asarray(rid, dtype="<i8"), xyz, src, *filters):
            a = np.asarray(arr)
            h.update(a.dtype.str.encode() + repr(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def pack(path, rooms):
    payload = {}
    for rid, xyz, src, filters in rooms:
        payload.update(
            {
                f"{rid}_xyz": xyz,
                f"{rid}_src": src,
                f"{rid}_a": filters[0],
                f"{rid}_b": filters[1],
            }
        )
    payload["ids"] = np.array([r[0] for r in rooms])
    payload["content_sha256"] = np.array(content_hash(rooms))
    # Temporary names are unique; concurrent readers only see the final ZIP.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        result = [
            (int(i), z[f"{i}_xyz"], z[f"{i}_src"], [z[f"{i}_a"], z[f"{i}_b"]])
            for i in z["ids"]
        ]
        if content_hash(result) != str(z["content_sha256"]):
            raise ValueError(f"Invalid compact RIR cache: {path}")
    return result


def cached_block(block, cache, load, require=False, write_missing=True):
    if cache is None:
        return load()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"block-{block}.npz"
    tick = time.monotonic()
    if (
        not write_missing
        and not path.exists()
        and not path.with_suffix(".lock").exists()
    ):
        if require:
            raise FileNotFoundError(path)
        return load()
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            rooms = unpack(path)
            return rooms, dict(
                block=block,
                origin="compact_hit",
                read_or_generate_s=time.monotonic() - tick,
                bytes=path.stat().st_size,
            )
        if require:
            raise FileNotFoundError(path)
        if not write_missing:
            return load()
        rooms, proof = load()
        t = time.monotonic()
        pack(path, rooms)
        proof.update(cache_write_s=time.monotonic() - t, bytes=path.stat().st_size)
        return rooms, proof
