"""Manual, post-run packet audit only. No automatic test discovery."""

import argparse
import json
from pathlib import Path


def audit(path, protocol):
    from v15.score import archived_config, read

    stage = path.parent.parent
    dataset = stage.parent.name
    name = path.parent.name
    if (
        dataset not in ("synth", "n01")
        or json.loads((stage / "protocol.json").read_text()) != protocol
    ):
        raise ValueError("wrong dataset or protocol")
    key = stage.name.removesuffix("_paced")
    if name not in ["s0", *protocol["stages"][key]]:
        raise ValueError("unknown comparison")
    synth = dataset == "synth"
    expected = archived_config(protocol, name, synth, stage.name.endswith("_paced"))
    _, _, rows, _ = read(path, expected_config=expected, channels=8 if synth else 16)
    if rows[0]["source_id"] != path.name:
        raise ValueError("wrong source")


if __name__ == "__main__":
    from v15.cli import authorize

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("run", type=Path)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    authorize(cfg, args.execute)
    paths = list(args.run.rglob("complete.json"))
    if not paths:
        raise ValueError("no complete sessions")
    for file in paths:
        audit(file.parent, cfg)
