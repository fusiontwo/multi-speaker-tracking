"""Compare installed inference snapshots with pinned publisher Git blobs and LFS objects."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import requests

from common.file_hash import sha256_file
from scripts.fetch_reproduction_snapshot import verify


def read(path):
    return json.loads(Path(path).read_text())


def releases():
    manifest = read("docs/rebuild/weights.json")
    dirs = {
        "pyannote_community1": next(Path("..").glob("acoustic-spatial-linguistic*/models/community1")),
        "diarizen": Path("../../motivation_exp/runs/20261105_adversarial/data/models/diarizen-wavlm-large-s80-md-v2"),
        "dicow": Path("../../motivation_exp/runs/20261105_adversarial/data/models/DiCoW_v3_3_large"),
        "dixtral": Path("checkpoints/dixtral_qa"),
    }
    for model, release in manifest.items():
        url = release["weights"] or ""
        if url.startswith("https://huggingface.co/"):
            yield model, url.removeprefix("https://huggingface.co/"), release["weight_revision"], dirs.get(model, Path("checkpoints") / model)
    for model, receipt, directory in (
        ("dicow-turbo", "docs/rebuild/dicow_turbo_weights.json", "checkpoints/dicow_v3_3_turbo"),
        ("diarizen-v1", "docs/rebuild/dicow_diarizen_v1_weights.json", "checkpoints/diarizen_s80_md"),
        ("dixtral-asr", "docs/reproduction/dixtral_asr_weights.json", "checkpoints/dixtral_asr"),
    ):
        info = read(receipt)
        yield model, info["repo"], info["revision"], Path(directory)
    tiger = read("checkpoints/tiger/provenance.json")
    yield "patse-initializer", tiger["repository"], tiger["revision"], Path("checkpoints/tiger")


def check(spec):
    model, repo, rev, directory = spec
    url = f"https://huggingface.co/api/models/{repo}/revision/{rev}"
    response = requests.get(url, params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    metadata = response.json()
    if metadata["sha"] != rev:
        raise ValueError(f"Publisher returned a different revision for {model}")
    files, absent = {}, []
    for item in metadata["siblings"]:
        name = item["rfilename"]
        path = directory / name
        if path.is_file():
            files[name] = dict(bytes=path.stat().st_size, matches=verify(path, item),
                               publisher_sha256=item.get("lfs", {}).get("sha256"),
                               publisher_git_blob=item["blobId"], actual_sha256=sha256_file(path))
        else:
            absent.append(name)
    if not files:
        raise ValueError(f"No files available to verify for {model} at {directory}")
    return model, dict(url=url, revision=rev, local=str(directory), files=files,
                       publisher_files_absent_from_snapshot=absent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        result = dict(pool.map(check, releases()))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
