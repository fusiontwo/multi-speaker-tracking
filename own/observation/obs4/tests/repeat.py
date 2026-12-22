"""Repeat the dual-expert fit in isolation, using only four frozen training and validation teacher files."""

from pathlib import Path
import subprocess, os, sys, torch, json

root = Path.cwd()
target = root / "experiments/repeat_experts"
for d in ("checkpoints", "results/raw", "logs"):
    (target / d).mkdir(exist_ok=True, parents=True)
for name in ("synth_train", "synth_dev", "real_train", "real_dev"):
    f = root / "results/raw" / f"teacher_{name}.npz"
    destination = target / "results/raw" / f.name
    if not destination.exists():
        destination.symlink_to(f)
    assert destination.resolve() == f and f.is_file()
assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
subprocess.run(
    [sys.executable, str(root / "training/robust.py")], cwd=target, check=True
)
out = {}
for method in ("robust", "average"):
    for seed in (13, 42, 73):
        filename = f"{method}_{seed}.pt"
        a, b = [
            torch.load(
                d / "checkpoints" / filename, map_location="cpu", weights_only=False
            )
            for d in (root, target)
        ]
        delta = max(
            (v - b["model"][k]).abs().max().item() for k, v in a["model"].items()
        )
        out[filename] = dict(
            max_abs=delta,
            epoch_match=a["epoch"] == b["epoch"],
            selection_match=a["sel"] == b["sel"],
        )
        print(filename, out[filename])
(target / "comparison.json").write_text(json.dumps(out, indent=2))
assert all(
    not v["max_abs"] and v["epoch_match"] and v["selection_match"] for v in out.values()
)
