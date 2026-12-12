"""Install the small revision-specific pure-Python wheels from upstream's hash-locked uv.lock."""

import argparse
import hashlib
import io
from pathlib import Path
import tomllib
from urllib.request import urlopen
import zipfile

from nemo_inputs import ASSETS

PINNED = "ca3f93a516ff172e32951928aea6f96a977a7600"
MAIN = "7a9b3ffd953fd47e2ed011c036776a2ea9556407"
PROFILES = {
    PINNED: (
        "nemo-ivan-logger",
        {
            "nv-one-logger-core",
            "nv-one-logger-training-telemetry",
            "nv-one-logger-pytorch-lightning-integration",
            "lightning",
            "pytorch-lightning",
            "lightning-utilities",
            "overrides",
        },
    ),
    MAIN: ("nemo-ivan-main-deps", {"lhotse"}),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("revision", choices=PROFILES)
    args = parser.parse_args()
    folder, names = PROFILES[args.revision]
    packages = tomllib.loads((args.checkout / "uv.lock").read_text())["package"]
    found = set()
    for pkg in packages:
        if pkg["name"] in names:
            (wheel,) = (
                w for w in pkg["wheels"] if w["url"].endswith("py3-none-any.whl")
            )
            with urlopen(wheel["url"], timeout=60) as response:
                raw = response.read()
            assert hashlib.sha256(raw).hexdigest() == wheel["hash"].removeprefix(
                "sha256:"
            )
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                archive.extractall(ASSETS / "tools" / folder)
            print(pkg["name"], pkg["version"])
            found.add(pkg["name"])
    if found != names:
        raise ValueError(f"Missing lock entries {names - found}")
