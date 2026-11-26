"""Acquire the pinned reference files needed for signal and evaluation audits."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import quote


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / ".artifacts").resolve()


def fetch(path, url, expected):
    def verify(candidate):
        with candidate.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {candidate}: {actual} (expected {expected})")

    if path.is_file():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
                        "--output", str(tmp), url], check=True)
        verify(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def acquire(group):
    def lock(name):
        return json.loads((BASE / "locks" / (name + ".json")).read_text())

    if group == "emma-scorer":
        index = lock("dicow-emma-scorer")
        for item in index["files"]:
            url = f"https://huggingface.co/spaces/{index['repo']}/resolve/{index['commit']}/{item['path']}"
            fetch(ROOT / "docs/emma-scorer" / item["path"], url, item["sha256"])
    elif group == "emma":
        index = lock("dicow-emma-reference")
        base_url = f"https://huggingface.co/spaces/{index['repo']}/resolve/{index['commit']}/"
        for item in index["files"]:
            name = Path(item["path"]).name
            fetch(ROOT / "docs/emma" / name, base_url + quote(item["path"]), item["sha256"])
        entry = lock("chime8-map")
        fetch(ROOT / "docs/chime8-map.json", entry["url"], entry["sha256"])
    elif group == "generators":
        for name, item in lock("mixture-generators").items():
            fetch(ROOT / "docs/mixture-generators" / name, item["url"], item["sha256"])
    elif group == "ava":
        entry = lock("ava-avd")
        fetch(ROOT / "data/ava-avd/annotations.tar.gz", entry["annotation_url"], entry["annotation_sha256"])
    elif group == "rsl-vad":
        entry = lock("rsl-vad-wheel")
        wheel = ROOT / "tools/wheels" / entry["filename"]
        fetch(wheel, entry["url"], entry["sha256"])
        subprocess.run([str(ROOT / "tools/bin/uv"), "pip", "install", "--no-deps",
                        "--python", str(ROOT / "env/phasecoder/bin/python"),
                        "--target", str(ROOT / "tools/rsl-vad"), str(wheel)], check=True)
    else:
        raise ValueError(group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["emma", "emma-scorer", "generators", "ava", "rsl-vad"])
    acquire(parser.parse_args().group)
