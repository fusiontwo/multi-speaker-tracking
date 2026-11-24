"""Download a pinned Hugging Face snapshot with Git blob and Git LFS verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import requests

from common.file_hash import sha256_file


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if item.get("lfs"):
        return sha256_file(path) == item["lfs"]["sha256"]
    with path.open("rb") as stream:
        blob = hashlib.sha1(f"blob {item['size']}\0".encode())
        for block in iter(lambda: stream.read(1 << 20), b""):
            blob.update(block)
    return blob.hexdigest() == item["blobId"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo")
    p.add_argument("revision")
    p.add_argument("directory", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    a = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", a.revision):
        p.error("Supply an immutable Git revision")
    session = requests.Session()
    if os.environ.get("HF_TOKEN"):
        session.headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    base = "https://huggingface.co"
    namespace = "datasets/" if a.repo_type == "dataset" else ""
    meta = session.get(
        f"{base}/api/{a.repo_type}s/{a.repo}/revision/{a.revision}",
        params={"blobs": "true"},
        timeout=40,
    )
    meta.raise_for_status()
    data = meta.json()
    if data["sha"] != a.revision:
        raise ValueError("Hub returned another revision")
    files = {}
    for item in sorted(data["siblings"], key=lambda f: f["size"]):
        name = item["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        dest = a.directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not verify(dest, item):
            if dest.exists():
                raise ValueError(f"Existing file failed verification: {dest}")
            tmp = dest.with_name(dest.name + ".partial")
            for attempt in range(5):
                offset = tmp.stat().st_size if tmp.exists() else 0
                if offset == item["size"] and verify(tmp, item):
                    break
                try:
                    with session.get(
                        f"{base}/{namespace}{a.repo}/resolve/{a.revision}/{name}",
                        headers={"Range": f"bytes={offset}-"}
                        if 0 < offset < item["size"]
                        else {},
                        stream=True,
                        timeout=(30, 120),
                    ) as response:
                        response.raise_for_status()
                        resume = response.status_code == 206 and offset > 0
                        if resume and not response.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected Content-Range")
                        with tmp.open("ab" if resume else "wb") as out:
                            for block in response.iter_content(1 << 20):
                                out.write(block)
                    if verify(tmp, item):
                        break
                    raise ValueError(f"Downloaded asset failed verification: {name}")
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
            if not verify(tmp, item):
                raise ValueError(name)
            tmp.replace(dest)
        sha = item["lfs"]["sha256"] if item.get("lfs") else sha256_file(dest)
        files[name] = {"bytes": item["size"], "sha256": sha}
        print(name, item["size"], flush=True)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(
        json.dumps(dict(repo=a.repo, repo_type=a.repo_type, revision=a.revision, files=files), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
