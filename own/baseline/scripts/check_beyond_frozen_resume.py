"""Compare continuous and resumed CPU training on short, disjoint original VoxConverse train/dev excerpts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from common.file_hash import sha256_file
from baselines.beyond_der.data import targets


def equal(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def check(manifest, revision):
    source = Path("baselines/beyond_der/data.py").resolve()
    repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    rows = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        if row["dataset"] == "voxconverse" and row["split"] not in rows and row["split"] in ("train", "dev"):
            # The speaker-normalized loss needs both speech and inactive frames for every retained speaker.
            for start in range(int(row["uem"][0][0]), int(row["uem"][0][1])-3):
                activity, _ = targets(row["utterances"], 400, float(start))
                if activity.shape[1] and (activity.sum(0) > 0).all() and (activity.sum(0) < 400).all():
                    row["uem"] = [[float(start), start + 4.0]]
                    rows[row["split"]] = row
                    break
    if rows.keys() != {"train", "dev"}:
        raise ValueError("Missing full-length source recording for a diagnostic excerpt")
    with tempfile.TemporaryDirectory(prefix="beyond-native-resume-") as workspace:
        root = Path(workspace)
        mounts = []
        for name in ("train_cached.py", "train.py", "model.py", "data.py", "losses.py"):
            original = source.with_name(name)
            old = root / name
            old.write_bytes(subprocess.check_output(["git", "-C", str(repo), "show",
                                                     revision+":"+str(original.relative_to(repo))]))
            mounts.extend(["--ro-bind", str(old), str(original)])
        subset = root / "manifest.jsonl"
        subset.write_text("".join(json.dumps(row)+"\n" for row in rows.values()))
        pinned = ["bwrap", "--die-with-parent", "--bind", "/", "/", "--dev-bind", "/dev", "/dev", *mounts,
                  "--setenv", "PYTHONPYCACHEPREFIX", str(root/"old-bytecode"), "--"]
        trainer = [sys.executable, "-m", "baselines.beyond_der.train_cached"]
        common = ["--manifest", str(subset), "--datasets", "voxconverse", "--config", "baselines/beyond_der/train_config.json",
                  "--device", "cpu", "--threads", "1", "--seed", "2026"]
        for folder, epoch in [("continuous", 2), ("resumed", 1)]:
            subprocess.run([*pinned, *trainer, *common, "--output", str(root/folder), "--stop-after-epoch", str(epoch)], check=True)
        subprocess.run([sys.executable, "-m", "scripts.resume_beyond_cached", *common, "--output", str(root/"resumed"),
                        "--resume", "--stop-after-epoch", "2"], check=True)
        original, replay = (torch.load(root/name/"latest.pt", map_location="cpu", weights_only=True)
                            for name in ("continuous", "resumed"))
        keys = ["epoch", "training_steps", "state_dict", "optimizer_state", "generator_state", "torch_rng_state",
                "training_provenance", "validation_der"]
        checks = {key: equal(original[key], replay[key]) for key in keys}
        checks["validation_rows"] = (root/"continuous/validation_002.json").read_bytes() == (root/"resumed/validation_002.json").read_bytes()
        if not all(checks.values()) or replay["training_steps"] != 2:
            raise ValueError(f"Resumed training differs: {checks}")
        return dict(source_manifest_sha256=sha256_file(manifest), diagnostic_manifest_sha256=sha256_file(subset),
                    inputs={split:dict(session=r["session"],uem=r["uem"],sha256=sha256_file(r["recordings"][0]["audio_paths"][0]))
                            for split,r in rows.items()}, original_data_source_sha256=sha256_file(root/"data.py"),
                    training_config_sha256=sha256_file("baselines/beyond_der/train_config.json"),
                    torch=str(torch.__version__), seed=2026, device="cpu", exact=checks,
                    state_dict_entries=len(replay["state_dict"]), optimizer_parameter_states=len(replay["optimizer_state"]["state"]),
                    updates=replay["training_steps"], scope="Four seconds per original train/dev recording. Checks restart behavior.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.manifest, args.revision)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
