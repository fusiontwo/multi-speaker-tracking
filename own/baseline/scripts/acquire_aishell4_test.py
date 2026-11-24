"""Acquire the AISHELL project's eight-channel test split and verify every file."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import tempfile

import requests
import soundfile as sf

REPO = "AISHELL/AISHELL-4"
REVISION = "aada72727856313b19d4a030383c426364931dbf"


def acquire(item, root, *, repo=REPO, revision=REVISION, local_name=None):
    rel = item["rfilename"]
    path = root / (local_name or rel)
    size = item["size"]
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{rel}"

    def verify(p):
        with p.open("rb") as inp:
            sha = hashlib.file_digest(inp, "sha256").hexdigest()
        if "lfs" in item:
            valid = sha == item["lfs"]["sha256"]
        else:
            valid = (
                hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest()
                == item["blobId"]
            )
        if p.stat().st_size != size or not valid:
            raise ValueError(f"Unverified {p}")
        return sha

    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            temporary = Path(scratch) / "download"
            with temporary.open("xb") as f:

                def part(start):
                    end = min(start + (4 << 20), size) - 1
                    for trial in range(6):
                        try:
                            res = requests.get(
                                url,
                                params={"r": f"{start}-{end}", "attempt": trial},
                                headers={"Range": f"bytes={start}-{end}"},
                                timeout=(15, 90),
                            )
                            res.raise_for_status()
                            if (
                                res.status_code != 206
                                or res.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{size}"
                            ) and not (
                                start == 0
                                and end + 1 == size
                                and res.status_code == 200
                            ):
                                raise IOError("Wrong HTTP range")
                            if len(res.content) != end - start + 1 or os.pwrite(
                                f.fileno(), res.content, start
                            ) != len(res.content):
                                raise IOError("Incomplete range")
                            break
                        except (requests.RequestException, IOError):
                            if trial == 5:
                                raise
                            time.sleep(2**trial)

                with concurrent.futures.ThreadPoolExecutor(4) as workers:
                    list(workers.map(part, range(0, size, 4 << 20)))
            sha = verify(temporary)
            try:
                os.link(temporary, path)
            except FileExistsError:
                verify(path)
    else:
        sha = verify(path)
    result = dict(file=rel, bytes=size, sha256=sha, source=url)
    if path.suffix == ".flac":
        info = sf.info(path)
        if info.channels != 8 or info.samplerate != 16000:
            raise ValueError(f"Unexpected audio header {path}")
        result.update(
            frames=info.frames, channels=info.channels, samplerate=info.samplerate
        )
    print(rel, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    resp = requests.get(
        f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
        params={"blobs": "true"},
        timeout=30,
    )
    resp.raise_for_status()
    meta = resp.json()
    if meta["sha"] != REVISION:
        raise ValueError("revision changed")
    files = [f for f in meta["siblings"] if f["rfilename"].startswith("test/")]
    if len(files) != 60:
        raise ValueError("Unexpected test split layout")
    need = sum(f["size"] for f in files if not (args.root / f["rfilename"]).exists())
    if shutil.disk_usage(args.root).free < need + (2 << 30):
        raise OSError("Insufficient space for original FLAC test split")
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(lambda i: acquire(i, args.root), files))
    receipt = args.root / "receipt.json"
    content = json.dumps(dict(revision=REVISION, files=rows), indent=2)
    with tempfile.TemporaryDirectory(dir=args.root) as scratch:
        staged = Path(scratch) / "receipt.json"
        staged.write_text(content)
        try:
            os.link(staged, receipt)
        except FileExistsError:
            if json.loads(receipt.read_text()) != json.loads(content):
                raise ValueError(f"Existing receipt differs: {receipt}")


if __name__ == "__main__":
    main()
