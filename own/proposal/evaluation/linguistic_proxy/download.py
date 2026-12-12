"""Fetch only pinned text encoders used for the measurement instrument."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CACHE = HERE / "checkpoint"
if __name__ == "__main__":
    for name, (repo, ref, expected) in json.loads((HERE/"method.json").read_text())["encoders"].items():
        dest = CACHE / name
        dest.mkdir(parents=True, exist_ok=True)
        for f in ("config.json","special_tokens_map.json","tokenizer_config.json","tokenizer.json","model.safetensors"):
            path = dest / f
            if not path.exists():
                tmp = path.with_suffix(".partial")
                iface = os.getenv("DOWNLOAD_INTERFACE")
                opts = ["--interface",iface] if iface else []
                subprocess.run(["curl",*opts,"--fail","--location","--silent","--show-error","--retry","3",
                                f"https://huggingface.co/{repo}/resolve/{ref}/{f}", "-o",str(tmp)],check=True)
                tmp.replace(path)
        with (dest/"model.safetensors").open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest() != expected:
                raise ValueError(f"Weight checksum mismatch for {name}")
        print(f"{name} verified",flush=True)
