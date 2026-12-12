"""Replay the first 1,024 paired clean updates from the saved optimizer without touching the trained run."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_joint_rotation as trainer
import numpy as np


def run(output):
    reference = trainer.OUT
    last = trainer.END + trainer.UPDATES
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for ext in ("json", "npz"):
            (work / f"rooms-0.{ext}").symlink_to(reference / f"rooms-0.{ext}")
        with patch.object(trainer, "OUT", work):
            trainer.train(last)
        result = {}
        for stem in ("weights", "draws"):
            filename = f"{stem}-{last}.npz"
            target = reference / filename
            copy = work / filename
            with np.load(target) as a, np.load(copy) as b:
                assert a.files == b.files
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
            result[stem] = dict(saved=trainer.digest(target), replay=trainer.digest(copy))
        result["parent_adam_and_weights"] = trainer.digest(trainer.PARENT / "resume.npz")
        result["updates"] = trainer.UPDATES
        output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with ExitStack() as stack:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            lock = stack.enter_context((trainer.R.ART / name).open("rb"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.output)
