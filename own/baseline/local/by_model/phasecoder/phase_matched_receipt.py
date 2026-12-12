"""Verify paired Small updates and held-out scores using both runs' serialized training draws."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "audit/phase-learning-20261211"


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def verify(output):
    folders = [
        ROOT / n
        for n in ("scratch-rooms", "fresh-release-small", "fresh-progressive-small")
    ]
    configs = [json.loads((p / "config.json").read_bytes()) for p in folders]
    a = configs[0]
    for cfg in configs[1:]:
        for k in (
            "start",
            "end",
            "files",
            "lr",
            "native_inputs",
            "batch",
            "micro",
            "generated_room_groups",
        ):
            assert a[k] == cfg[k], k
    assert configs[2]["parent_weights_sha256"] == sha(
        ROOT / "progressive-small/weights-5120.npz"
    )
    receipts = []
    draws = []
    for step in range(256, 8193, 256):
        chunks = []
        paths = [folder / f"draws-{step:05d}.npz" for folder in folders]
        for path in paths:
            with np.load(path) as x:
                assert int(x["first_step"]) == step - 256 and x["draws"].shape == (
                    256 * 16,
                    6,
                )
                chunks.append(x["draws"])
        for chunk in chunks[1:]:
            np.testing.assert_array_equal(chunks[0], chunk)
        draws.append(chunks[0])
        lrs = [
            json.loads((folder / f"step-{step:05d}.json").read_bytes())["lr"]
            for folder in folders
        ]
        assert len(set(lrs)) == 1
        receipts.append(dict(step=step, lr=lrs[0], sha256=[sha(p) for p in paths]))
    data = np.concatenate(draws)
    unique = len(np.unique(data[:, [2, 4]], axis=0))
    result = dict(
        batch=16,
        micro=8,
        accumulation=2,
        updates=8192,
        examples=len(data),
        crops=len(np.unique(data[:, :2], axis=0)),
        speakers=len({a["files"][v].split("-")[0] for v in data[:, 0]}),
        unique_multichannel_rirs=unique,
        inputs_per_scene=1,
        receipts=receipts,
        arms={},
    )
    for folder in folders:
        endpoint = json.loads((folder / "real/endpoint.json").read_bytes())
        scores = {
            s: [
                endpoint["splits"][s]["gi_known_count_250ms"][k]
                for k in ("macro_mae", "macro_acc10")
            ]
            for s in ("test", "dev")
        }
        scores["locata"] = endpoint["splits"]["locata"]["equal_split_macro"]
        last = json.loads((folder / "step-08192.json").read_bytes())
        checkpoint = sha(folder / "weights-8192.npz")
        assert checkpoint == endpoint["checkpoint_sha256"]
        result["arms"][folder.name] = dict(
            checkpoint=checkpoint,
            resume_sha256=sha(folder / "resume.npz"),
            endpoint=scores,
            gpu_wall_s=last["gpu_wall_seconds"],
            heldout_hits={k: v["hits"] for k, v in last["panels"].items()},
        )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    verify(p.parse_args().output)
