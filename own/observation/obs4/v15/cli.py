"""No inference dependencies imported on the default or denied path."""

import argparse
import json
from pathlib import Path


def authorize(config, explicit):
    if config.get("allow_experiments") is not True or explicit is not True:
        raise PermissionError(
            "Experiments locked. Both configuration and explicit execution required."
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "task",
        choices=[
            "check",
            "train",
            "infer",
            "score",
            "benchmark",
            "suite",
            "export-device",
        ],
        default="check",
        nargs="?",
    )
    p.add_argument("--config", type=Path, default=Path("configs/implementation.json"))
    p.add_argument("--execute", action="store_true")
    p.add_argument("--run", type=Path)
    p.add_argument(
        "--stage", choices=["E0", "E1", "E2", "E3", "E4", "E5", "all"], default="all"
    )
    p.add_argument("--dataset", choices=["n01", "synth"], default="synth")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.task == "check":
        from .runner import validate

        validate(cfg)
        print("configuration valid, no backend opened")
        return
    authorize(cfg, args.execute)
    if not args.run:
        p.error("provide --run")
    from .runner import execute

    execute(args, cfg)


if __name__ == "__main__":
    main()
