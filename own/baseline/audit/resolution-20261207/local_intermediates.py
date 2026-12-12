"""Inventory or verify the retained local outputs behind the December 7 runs."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[1]
manifest = here/"local-intermediates.tsv"
locations = ["audit/diarizen-v2-followup/full-meeting", "audit/completion-20261203/dixtral"] + [
    f"audit/resolution-20261207/{name}" for name in (
        "dicow-prefix", "dicow-decoder", "dicow-mask", "dicow-residual", "dicow-full",
        "dicow-mask-native-a", "dicow-mask-native-b", "nemo-full", "nemo-stable-full")]


def inspect(relative):
    path = root/relative
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=relative, bytes=str(path.stat().st_size), sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true", help="write the initial local output inventory")
    options = parser.parse_args()
    if options.inventory:
        if manifest.exists():
            raise FileExistsError(manifest)
        raw = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z", "--", *locations], cwd=root)
        entries = [name.decode() for name in raw.split(b"\0") if name]
        if not entries:
            raise ValueError("No untracked outputs found in the measured runs")
        pending = manifest.with_suffix(".pending")
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path","bytes","sha256"], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for relative in entries:
                writer.writerow(inspect(relative))
        pending.replace(manifest)
    else:
        with manifest.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if inspect(row["path"]) != row:
                    raise ValueError(f"Local evidence differs at {row['path']}")


if __name__ == "__main__":
    main()
