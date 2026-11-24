"""Stage the 80 official NOTSOFAR meetings for per-microphone inference."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "roster", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    roster = json.loads(a.roster.read_text())
    sessions = {
        row["session"]: row
        for row in map(json.loads, a.manifest.open())
        if row["dataset"] == "notsofar" and row["split"] == "test"
    }
    if len(roster) != 160 or len({x["session"] for x in roster}) != 80:
        raise ValueError("Expected the organizer's paired 80-meeting roster")
    paths = {}
    for row in roster:
        sid, device = row["session"], row["recording"]
        rec = next(r for r in sessions[sid]["recordings"] if r["recording"] == device)
        for i, (source, rel, digest) in enumerate(
            zip(rec["audio_paths"], row["channels"], row["input_sha256"], strict=True)
        ):
            source = Path(source)
            if source.relative_to(source.parents[1]).as_posix() != rel:
                raise ValueError(source)
            if device.startswith("mc_rockfall_") and i > 0:
                continue
            tail = f"ch{i}" if device == "mc_plaza_0" else "rockfall"
            dest = sid + "_" + tail + ".wav"
            with source.open("rb") as f:
                if (
                    hashlib.file_digest(f, "sha256").hexdigest() != digest
                    or dest in paths
                ):
                    raise ValueError(source)
            paths[dest] = source.resolve()
    if len(paths) != 640:
        raise ValueError(
            "Expected seven plaza inputs and a separate device per session"
        )
    a.output.mkdir(parents=True, exist_ok=False)
    for dest, source in paths.items():
        (a.output / dest).symlink_to(source)


if __name__ == "__main__":
    main()
