"""Fetch a fixed, paired measured-room panel from the dEchorate SOFA distribution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
import h5py
import numpy as np

ROOT = "https://sofacoustics.org/data/database/dechorate/"
CONDITIONS = ("000000", "011000", "011111")


def obtain(item):
    cache, name = item
    path = cache / (name + ".sofa")
    if not path.is_file():
        request = urllib.request.Request(
            ROOT + path.name, headers={"User-Agent": "PhaseCoder-reproduction"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    with h5py.File(path) as f:
        assert (
            f.attrs["Title"].decode() == name
            and f.attrs["DatabaseName"] == b"dEchorate"
        )
        assert f["Data.SamplingRate"][0] == 48000 and not f["Data.Delay"][:].any()
        xyz = f["ReceiverPosition"][:, :, 0]
        src = f["SourcePosition"][0]
        assert np.linalg.norm(xyz.mean(0) - f["ListenerPosition"][0]) < 0.05
        for k in ("SourcePosition", "ReceiverPosition"):
            assert (
                f[k].attrs["Type"] == b"cartesian" and f[k].attrs["Units"] == b"metre"
            )
        return (
            name,
            f["Data.IR"][0],
            xyz,
            src,
            {
                "url": ROOT + path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "room_description": f.attrs["RoomDescription"].decode(),
                "receiver": f.attrs["ReceiverDescription"].decode(),
            },
        )


def main(cache, manifest):
    cache.mkdir(parents=True, exist_ok=True)
    names = [
        f"dEchorate_room{room}_src{s}_arr{a}_mics{5 * a - 4}-{5 * a}"
        for room in CONDITIONS
        for s in range(1, 5)
        for a in (1, 2)
    ]
    rows = []
    with ThreadPoolExecutor(3) as pool:
        for name, h, xyz, src, row in pool.map(obtain, [(cache, n) for n in names]):
            assert h.shape == (5, 48000)
            np.savez(cache / (name + ".npz"), rir=h, xyz=xyz, src=src)
            rows.append(dict(name=name, **row))
    if manifest.exists() and json.loads(manifest.read_text()) != rows:
        raise ValueError("Measured input bytes changed")
    manifest.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    main(a.cache, a.manifest)
