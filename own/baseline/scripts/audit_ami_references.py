"""Verify the public AMI test annotation roster and Git blob bytes at the experiment revision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import requests

from common.file_hash import sha256_file


REPOSITORY = "BUTSpeechFIT/AMI-diarization-setup"
REVISION = "2509d8933721023fab4def2618aabd5c28eb82e9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    response = requests.get(
        f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}",
        params={"recursive": "1"}, timeout=30,
    )
    response.raise_for_status()
    tree = response.json()
    if tree["truncated"]:
        raise ValueError("Incomplete publisher tree")
    entries = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    files = {}
    for folder, suffix in (("only_words/rttms/test", ".rttm"), ("uems/test", ".uem")):
        local = {p.relative_to(args.directory).as_posix() for p in (args.directory / folder).glob("*" + suffix)}
        remote = {name for name in entries if name.startswith(folder + "/") and name.endswith(suffix)}
        if local != remote or len(remote) != 16:
            raise ValueError(f"Publisher and local split differ in {folder}")
        files.update({name: entries[name] for name in sorted(remote)})

    def verify(name):
        path = args.directory / name
        data = path.read_bytes()
        local_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if local_blob != files[name]:
            raise ValueError(f"Annotation differs from author Git blob in {name}")
        return name, dict(git_blob=local_blob, sha256=sha256_file(path), bytes=len(data))

    with ThreadPoolExecutor(4) as pool:
        report = dict(repository=REPOSITORY, revision=REVISION, annotations=dict(pool.map(verify, files)))
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
