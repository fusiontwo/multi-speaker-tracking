"""Materialize only the missing Plaza channels for eligible training meetings."""

import concurrent.futures
import hashlib
import json
import os
import subprocess
from language import rows
from manifest import HERE, PROPOSAL

REV = "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"


def main():
    ids = {r["meeting"] for r in rows("meetings") if r["role"] == "train" and r["clean_targets"]}
    manifest = [json.loads(x) for x in (PROPOSAL / "data/inventory.jsonl").open()]
    audio = [
        r
        for r in manifest
        if r["path"].endswith(".wav") and "/mc_plaza_0/" in r["path"] and r["path"].split("/")[-3] in ids
    ]
    assert len(audio) == len(ids) * 7

    def fetch(row):
        path = HERE / "assets/notsofar" / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["lfs"]["oid"]:
            return
        tmp = path.with_suffix(".tmp")
        interface = os.environ.get("NOTSOFAR_DOWNLOAD_INTERFACE")
        network_args = ["--interface", interface] if interface else []
        subprocess.run(
            [
                "curl",
                *network_args,
                "-fsSL",
                "--retry",
                "3",
                f"https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/{REV}/" + row["path"],
                "-o",
                str(tmp),
            ],
            check=True,
        )
        assert hashlib.sha256(tmp.read_bytes()).hexdigest() == row["lfs"]["oid"]
        tmp.replace(path)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, audio))


if __name__ == "__main__":
    main()
