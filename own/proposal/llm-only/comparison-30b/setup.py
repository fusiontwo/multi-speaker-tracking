"""Fetch pinned llama.cpp CPU binaries and GGUFs into the comparison directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / "config.json").read_text())


def fetch(url, path, expected):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() == expected:
                return
        raise ValueError(f"Existing file has a different digest: {path}")
    partial = path.with_suffix(path.suffix+".partial")
    interface = os.environ.get("DOWNLOAD_INTERFACE")
    opts = ["--interface",interface] if interface else []
    subprocess.run(["curl","-fLSs","--retry","4","--retry-all-errors","-C","-",*opts,url,
                    "-o",str(partial)],check=True)
    with partial.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
            raise ValueError(f"Downloaded artifact has a different digest: {partial}")
    partial.replace(path)


if __name__=="__main__":
    version = CFG["runtime_release"]
    root = BASE/".runtime"
    archive = root/"cpu.tgz"
    fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{version}/llama-{version}-bin-ubuntu-x64.tar.gz",
          archive,CFG["runtime_archive_sha256"])
    subprocess.run(["tar","-xf",str(archive),"-C",str(root)],check=True)
    for m in CFG["models"].values():
        fetch(f"https://huggingface.co/{m['repository']}/resolve/{m['revision']}/{m['filename']}",
              BASE/"checkpoint"/m["subdir"]/m["filename"],m["sha256"])
