"""Acquire the original Kaldi AMI training split from an immutable, WAV-hashed mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import requests

from common.file_hash import sha256_file
from scripts.acquire_aishell4_test import acquire
from scripts.prepare_dover_original_ami import train_audio


REPO = "ggfox00000/dia-AMICorpus-all"
REVISION = "a249db53de253a3a0a864c93a51d613159dfec7c"


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2)
        tmp.write("\n")
    os.replace(tmp.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    splits = json.loads((args.evidence / "dataset.json").read_text())["splits"]
    roster = sorted(splits["train"]["annotated"])
    res = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
                       params={"blobs": "true"}, timeout=45)
    res.raise_for_status()
    meta = res.json()
    if meta["sha"] != REVISION:
        raise ValueError("Mirror revision changed")
    items = {f["rfilename"].split("/")[1]: f for f in meta["siblings"]
             if f["rfilename"].endswith(".Mix-Headset.wav")}
    expected = {sid for split in splits.values() for sid in split["annotated"]}
    if set(items) != expected or len(roster) != 137 or len(expected) != 171:
        raise ValueError("AMI roster mismatch")
    original = args.work / "train_audio"
    anchors = {r["session"]: r["wav_sha256"] for r in json.loads(Path("docs/rebuild/ami_ihm.json").read_text())}
    dev_audio = json.loads(Path("results/audit_16/web/ls_ami_development.json").read_text())["audio"]
    anchors.update({sid: r["wav_sha256"] for sid, r in dev_audio.items()})
    for receipt in original.glob("*.json"):
        r = json.loads(receipt.read_text())
        anchors[r["session"]] = r["wav_sha256"]
    for sid, digest in anchors.items():
        if items[sid]["lfs"]["sha256"] != digest:
            raise ValueError(f"Archived WAV and mirror differ for {sid}")
    source = dict(repository=REPO, revision=REVISION,
                  archived_wav_matches=anchors, train_sessions=len(roster),
                  wav_files={sid: dict(bytes=f["size"], sha256=f["lfs"]["sha256"]) for sid, f in sorted(items.items())})
    write_json(args.evidence / "mirror_index.json", source)
    folder = args.work / "train_audio_mirror"
    folder.mkdir(parents=True, exist_ok=True)

    def one(sid):
        item = items[sid]
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item['rfilename']}"
        receipt = original / (sid + ".json")
        if receipt.exists() and not (folder / (sid + ".json")).exists():
            prior = json.loads(receipt.read_text())
            flac = original / (sid + ".flac")
            if prior["wav_sha256"] != item["lfs"]["sha256"] or sha256_file(flac) != prior["flac_sha256"]:
                raise ValueError(f"Original AMI copy differs for {sid}")
            dest = folder / flac.name
            if not dest.exists():
                os.link(flac, dest)
            write_json(folder / receipt.name, {**prior, "source": url, "identical_original": prior["source"]})

        def download(_, path):
            acquire(item, path.parent, repo=REPO, revision=REVISION, local_name=path.name)

        return train_audio(sid, folder, url=url, download=download, expected_sha=item["lfs"]["sha256"])

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(one, roster))
    write_json(args.evidence / "audio_mirror.json",
               dict(repository=REPO, revision=REVISION, files=rows, frames=sum(r["frames"] for r in rows)))


if __name__ == "__main__":
    main()
