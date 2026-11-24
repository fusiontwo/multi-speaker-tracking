"""Check model assets and fetch pinned upstream source into an independent checkout."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from common.file_hash import sha256_file as checksum

ROOT = Path(__file__).resolve().parents[1]


def tree_checksum(path):
    digest = hashlib.sha256()
    for file in sorted(path.rglob("*")):
        if file.is_file():
            digest.update(str(file.relative_to(path)).encode())
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
    return digest.hexdigest()


def fetch_sources(registry, destination):
    for name, item in registry.items():
        target = destination / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                stage = Path(tmp) / "source"
                subprocess.run(["git", "init", "--quiet", str(stage)], check=True)
                subprocess.run(
                    ["git", "-C", stage, "remote", "add", "origin", item["url"]],
                    check=True,
                )
                fetch = [
                    "git",
                    "-C",
                    stage,
                    "fetch",
                    "--no-tags",
                    "--depth=1",
                    "--filter=blob:none",
                    "origin",
                    item["commit"],
                ]
                subprocess.run(fetch, check=True)
                subprocess.run(
                    [
                        "git",
                        "-C",
                        stage,
                        "checkout",
                        "--quiet",
                        "--detach",
                        "FETCH_HEAD",
                    ],
                    check=True,
                )
                if not target.exists():
                    stage.rename(target)
        absolute = subprocess.check_output(
            ["git", "-C", target, "rev-parse", "--show-toplevel"], text=True
        ).strip()
        head = subprocess.check_output(
            ["git", "-C", target, "rev-parse", "HEAD"], text=True
        ).strip()
        if Path(absolute).resolve() != target.resolve() or head != item["commit"]:
            raise ValueError(
                f"{target} does not contain the pinned source {item['commit']}"
            )
        status = subprocess.check_output(
            ["git", "-C", target, "status", "--porcelain", "--untracked-files=no"],
            text=True,
        )
        if status.strip():
            raise ValueError(f"Local changes to tracked files in {target}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    fetch = sub.add_parser("sources")
    fetch.add_argument("destination", type=Path)
    fetch.add_argument(
        "--only", nargs="+", help="Fetch just these registered source IDs"
    )
    verify = sub.add_parser("verify")
    verify.add_argument("output", type=Path)
    verify.add_argument(
        "--paths", type=Path, help="JSON mapping registered asset paths to local paths"
    )
    verify.add_argument(
        "--include-auxiliary",
        action="store_true",
        help="Also verify downstream ASR, x-vector and MC initialization archives",
    )
    args = p.parse_args()
    if args.action == "sources":
        pins = json.loads((ROOT / "docs/reproduction/source_pins.json").read_text())
        fetch_sources(
            {name: pins[name] for name in args.only} if args.only else pins,
            args.destination,
        )
        return
    paths = json.loads(args.paths.read_text()) if args.paths else {}
    assets = json.loads((ROOT / "docs/reproduction/checkpoint_files.json").read_text())
    if args.include_auxiliary:
        extra = json.loads(
            (ROOT / "docs/reproduction/auxiliary_checkpoint_files.json").read_text()
        )
        for model, files in extra.items():
            assets[model].extend(files)
    rows = []
    for model, files in assets.items():
        for file in files:
            name = file["path"]
            physical = Path(paths.get(name, ROOT / name))
            actual = None
            if physical.exists():
                actual = (
                    tree_checksum(physical) if physical.is_dir() else checksum(physical)
                )
            rows.append(
                dict(
                    model=model,
                    path=name,
                    expected=file["sha256"],
                    actual=actual,
                    matches=actual == file["sha256"],
                )
            )
    args.output.write_text(json.dumps(rows, indent=1) + "\n")
    if not all(row["matches"] for row in rows):
        raise SystemExit(
            f"{sum(not r['matches'] for r in rows)} missing or mismatching assets"
        )


if __name__ == "__main__":
    main()
