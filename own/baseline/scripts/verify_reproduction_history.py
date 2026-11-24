"""Verify an immutable historical audit without changing the current working tree."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from evaluation.io import digest


def git(*args):
    return subprocess.run(
        ["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--revision", default="3e334d8de078c3888489ddb047be5c4dc273de46"
    )
    parser.add_argument(
        "--manifest", default="results/metrics/final_implementation_audit/SHA256SUMS"
    )
    args = parser.parse_args()
    prefix = git("rev-parse", "--show-prefix").decode().strip()
    manifest = git("show", f"{args.revision}:{prefix}{args.manifest}")
    rows = {}
    for line in manifest.decode().splitlines():
        expected, name = line.split(maxsplit=1)
        path = prefix + name
        current = digest(name) if Path(name).is_file() else None
        revision = args.revision
        try:
            historical = hashlib.sha256(git("show", f"{revision}:{path}")).hexdigest()
        except subprocess.CalledProcessError:
            historical = None
        if historical != expected:
            revision = None
            for rev in git("rev-list", args.revision, "--", path).decode().splitlines():
                output = subprocess.run(
                    ["git", "show", f"{rev}:{path}"], capture_output=True
                )
                if (
                    output.returncode == 0
                    and hashlib.sha256(output.stdout).hexdigest() == expected
                ):
                    revision = rev
                    break
        rows[name] = dict(
            expected=expected, working_tree=current, recovered_from=revision
        )
    result = dict(
        manifest_revision=args.revision,
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        count=len(rows),
        recovered=sum(bool(r["recovered_from"]) for r in rows.values()),
        differences={
            k: v for k, v in rows.items() if v["working_tree"] != v["expected"]
        },
        unresolved=[name for name, row in rows.items() if not row["recovered_from"]],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if result["unresolved"]:
        raise SystemExit("Some historical bytes remain unverified")


if __name__ == "__main__":
    main()
