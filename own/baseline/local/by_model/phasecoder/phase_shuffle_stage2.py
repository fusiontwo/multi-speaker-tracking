"""Start or resume the separate paper-schedule B512 noisy stage from its completed clean checkpoint."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_pipeline_train as training


def bind(clean, output):
    target = clean / "weights-670000.npz"
    receipt = clean / "step-670000.json"
    if not target.is_file() or not receipt.is_file():
        raise ValueError("The B512 clean stage has not reached 670000 updates")
    config = json.loads((clean / "config.json").read_text())
    progress = json.loads(receipt.read_text())
    if (
        config["batch"] != 512
        or config["plan"]["stage1_horizon"] != 1500000
        or progress["step"] != 670000
        or progress["sample_exposure"] != 670000 * 512
    ):
        raise ValueError(
            "Checkpoint counters or clean schedule differ from the registered plan"
        )
    link = output / "clean" / target.name
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target.resolve())
    except FileExistsError:
        if not link.samefile(target):
            raise ValueError(
                f"Another clean checkpoint is already bound at {link}"
            ) from None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clean", type=Path)
    p.add_argument("stage_root", type=Path)
    p.add_argument("--until", type=int, default=30000)
    p.add_argument(
        "--minutes", type=int, choices=range(1, 56), default=45, metavar="1..55"
    )
    a = p.parse_args()
    bind(a.clean, a.stage_root)
    training.ROOT = a.stage_root.resolve()
    # The established runner takes its own GPU leases and performs disk and memory preflight.
    training.run(
        argparse.Namespace(
            stage="noisy",
            parent_step=670000,
            until=a.until,
            minutes=a.minutes,
            prefetch_microbatch=True,
        )
    )
