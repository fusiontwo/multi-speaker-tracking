"""Replay 1,024 updates in isolation and distinguish draw, weight and Adam reproducibility."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_joint_rotation as trainer
import numpy as np


def repeat_wave(output):
    rng = np.random.default_rng(1445)
    args = (rng.integers(-20000, 20000, (16, 5536), dtype="i2"),
            rng.uniform(2.9, 3.1, (16, 5, 3)).astype("f4"),
            rng.uniform(.1, 5.9, (16, 3)).astype("f4"),
            np.array([6, 6, 6], "f4"), np.full(6, .7, "f4"))
    first = np.asarray(trainer.early_wave(*args))
    differences = []
    for _ in range(14):
        current = np.asarray(trainer.early_wave(*args))
        differences.append(float(np.abs(current - first).max()))
    output.write_text(json.dumps({"seed": 1445, "xla_flags": os.environ.get("XLA_FLAGS"),
                                  "max_absolute_differences": differences}, indent=2) + "\n")


def run(output, previous):
    reference = trainer.OUT
    last = trainer.END + trainer.UPDATES
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for ext in ("json", "npz"):
            (work / f"rooms-0.{ext}").symlink_to(reference / f"rooms-0.{ext}")
        with patch.object(trainer, "OUT", work):
            trainer.train(last)
        result = {"xla_flags": os.environ.get("XLA_FLAGS"),
                  "parent_adam_and_weights": trainer.digest(trainer.PARENT / "resume.npz"),
                  "updates": trainer.UPDATES}
        for stem in ("draws", "weights"):
            filename = f"{stem}-{last}.npz"
            target = reference / filename
            copy = work / filename
            with np.load(target) as a, np.load(copy) as b:
                assert a.files == b.files
                if "__names__" in a.files:
                    np.testing.assert_array_equal(a["__names__"], b["__names__"])
                err = max(float(np.max(np.abs(a[k] - b[k]))) for k in a.files if k != "__names__")
            result[stem] = dict(saved=trainer.digest(target), replay=trainer.digest(copy),
                                max_absolute_difference=err)
        # The final tree leaf is wall-clock time, which varies for every replay.
        sha = hashlib.sha256()
        with np.load(work / "resume.npz") as archive:
            for key in archive.files[:-1]:
                sha.update(archive[key].tobytes())
        result["replay_state_excluding_elapsed_sha256"] = sha.hexdigest()
        if previous:
            first = json.loads(previous.read_text())
            result["independent_replay_exact"] = all(result[k] == first[k] for k in
                 ("draws", "weights", "replay_state_excluding_elapsed_sha256",
                  "parent_adam_and_weights", "xla_flags"))
        output.write_text(json.dumps(result, indent=2) + "\n")
        assert result["draws"]["max_absolute_difference"] == 0
        if previous:
            assert result["independent_replay_exact"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--wave-only", action="store_true")
    args = p.parse_args()
    with ExitStack() as stack:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            lock = stack.enter_context((trainer.R.ART / name).open("rb"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        if args.wave_only:
            repeat_wave(args.output)
        else:
            run(args.output, args.compare)
