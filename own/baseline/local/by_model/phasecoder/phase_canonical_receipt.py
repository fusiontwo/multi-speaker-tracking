"""Verify the uninterrupted AdamW and collect post-Nyquist Small measurements."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_continue_cost import stage, read


def sha(path):
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def leaves(z):
    return dict(
        zip(
            z["__names__"].tolist(),
            sorted(k for k in z.files if k != "__names__"),
            strict=True,
        )
    )


def run(root, output):
    parent = root / "crossed"
    run = root / "canonical"
    assert (
        sha(parent / "state-50000.npz")
        == read(run / "nyquist-parent.json")["state_sha256"]
    )
    resource = stage(run, 50000, 75000, read(parent / "step-50000.json"))
    gpu = read(output / "held-gpu/scores.json")
    noise = read(output / "detection.json")["measurements"]
    result = {}
    for step in (50000, 60000, 75000):
        where = parent if step == 50000 else run
        recorded = read(where / f"step-{step}.json")
        state = where / f"state-{step}.npz"
        weights = where / f"weights-{step}.npz"
        with np.load(state) as z, np.load(weights) as w:
            key = leaves(z)
            k2 = leaves(w)
            (count,) = (k for k in key if k.endswith(".count"))
            assert int(z[key[count]]) == int(z[key["[2]"]]) == step
            for name, k in k2.items():
                np.testing.assert_array_equal(w[k], z[key["[0]" + name]])
            assert all(np.isfinite(z[k]).all() for k in key.values())
        tag = f"step{step}"
        gs = gpu[tag]
        assert gs["sha256"] == sha(weights)
        ps = gs["panels"]
        held = [v for k, v in ps.items() if k.endswith("ch_clean")]
        row = dict(
            step=step,
            state_sha256=sha(state),
            weights_sha256=sha(weights),
            matched_weights=len(k2),
            state_leaves=len(key),
            train_ce=recorded["loss"],
            lr=recorded["lr"],
            session_s=recorded["training_session_s"],
            array_hits=ps["array"]["hits"],
            room_forced_hits=sum(v["hits"] for v in held),
            room_emitted_hits=sum(round(v["all_active_hits"] * v["active"]) for v in held),
            held_ce=sum(v["total_loss"] * (v["active"] + v["negative"]) for v in held)
            / 192,
        )
        if step > 50000:
            logged = [
                v for k, v in recorded["panels"].items() if k.endswith("ch_clean")
            ]
            assert [v["hits"] for v in logged] == [v["hits"] for v in held]
            ladder = read(output / f"ladder-{step}/scores.json")["scores"][tag]
            endpoint = read(output / f"real-{step}/endpoint.json")["splits"]
            row.update(
                gradient_norm=recorded["gradient_norm"],
                parameter_update_norm=recorded["parameter_update_norm"],
                direction_entropy=sum(
                    v["direction_entropy_nats"] * v["active"] for v in logged
                )
                / 188,
                coverage=sum(v["coverage"] * v["active"] for v in held) / 188,
                raw_class_histogram=np.sum(
                    [v["native_histogram"] for v in held], axis=0
                ).tolist(),
                ladder_native_hits={k: v["native_hits"] for k, v in ladder.items()},
                noise_fpr=noise["clean" if step == 60000 else "noisy"]["noise"]["fpr"],
                real_local_macro={
                    k: [
                        v["gi_known_count_250ms"]["macro_mae"],
                        v["gi_known_count_250ms"]["macro_acc10"],
                    ]
                    if k != "locata"
                    else v["equal_split_macro"]
                    for k, v in endpoint.items()
                },
            )
        result[step] = row
    assert sha(run / "resume.npz") == result[75000]["state_sha256"]
    (output / "milestones.json").write_text(
        json.dumps(dict(stages=result, training_cost=resource), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
