"""Record only software versions and the device named in the runs."""

import sys
import subprocess
import json
from importlib.metadata import version
from .data import OUT, M


def main():
    print("Python", sys.version.split()[0])
    print("Host code base", M["base"])
    q = json.loads((OUT / "task6_recording1/run.json").read_text())
    print("Inference", q["device"], "torch", q["torch"])
    for lib in (
        "torch",
        "transformers",
        "numpy",
        "scipy",
        "rapidfuzz",
        "tokenizers",
        "safetensors",
    ):
        print(lib, version(lib))
    print("Rendering")
    subprocess.run(
        [
            sys.argv[1],
            "-c",
            "from importlib.metadata import version;import sys;print('Python',sys.version.split()[0]);[print(m,version(m)) for m in ('numpy','matplotlib','pymupdf','pillow')]",
        ],
        check=True,
    )
    subprocess.run(["libreoffice", "--version"], check=True)


if __name__ == "__main__":
    main()
