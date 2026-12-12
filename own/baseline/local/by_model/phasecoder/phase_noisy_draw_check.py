"""Replay the recorded noisy training draws and measure realized source, noise and mixture energy."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import SegmentSpeech, R, RUN
from phase_reference import public
import jax
import jax.numpy as jnp
import numpy as np


def run(out):
    folder = RUN / "paired-noisy"
    manifest = json.loads((RUN / "paired-rotation" / "config.json").read_text())[
        "training_files"
    ]
    files = {p.stem: p for p in R.libri_files("train-clean-100")}
    hp, g, _, r, u = public()
    render = R.make_fns(g, r, hp, u)["wave"]

    @jax.jit
    def levels(b):
        ones = jnp.ones_like(b["keep_s"])
        x = render(dict(spc=b["spc"], rir=b["rir"], keep_s=ones))
        d = render(dict(spc=b["dsp"], rir=b["drir"], keep_s=ones))
        mix = render(b)
        rms = lambda w: jnp.sqrt(jnp.mean(w * w, axis=(1, 2)))
        sx, sd = rms(x), rms(d)
        gain = jnp.where(
            sd * sd > 1e-12, sx / jnp.maximum(sd, 1e-6) * 10 ** (-b["snr"] / 20), 0.0
        )
        return rms(mix), sx * b["keep_s"], sd * gain * b["keep_d"], sd

    bank = R.Window()
    shards = [
        RUN / root / f"rooms-{j}.npz"
        for root in ("native-rooms", "paired-rotation")
        for j in range(8)
    ]
    bank.keys = list(range(len(shards)))
    bank.shards = {i: R.load_shard(p) for i, p in enumerate(shards)}
    bank.counts = [len(bank.shards[i]["room"]) for i in bank.keys]
    rooms = np.concatenate([bank.shards[i]["room"] for i in bank.keys])
    candidates = {c: np.flatnonzero(3 + rooms % 6 == c) for c in range(3, 9)}
    noise = R.load_esc({1, 2, 3, 4})
    table = []
    for path in sorted(folder.glob("draws-*.npz")):
        with np.load(path) as z:
            n = int(z["first_step"])
            expected = z["draws"].reshape(-1, 16, 7)
        group = (n // 256) % 16
        speech = SegmentSpeech(
            [files[k] for k in manifest[256 * group : 256 * (group + 1)]]
        )
        ids = np.array([manifest.index(name) for name in speech.names])
        for offset, old in enumerate(expected):
            rng = np.random.default_rng([15807, n + offset])
            c = int(rng.integers(3, 9))
            dry, crops = speech.draw(rng, R.LH - 1)
            b = R.assemble(
                rng,
                c,
                16,
                bank,
                list(dry),
                noise,
                aligned_contexts=True,
                fixed_layout=True,
                label_rir_support=True,
                entry_ids=rng.choice(candidates[c], 16),
                room_metadata=True,
                source_metadata=True,
                provenance=True,
            )
            actual = np.column_stack(
                (
                    ids[crops[:, 0]],
                    crops[:, 1],
                    2 * b["room_id"] + b["entry_index"] % 2,
                    np.full(16, c),
                    b["lab"][:, 0],
                    b["keep_d"],
                    b["snr"],
                )
            )
            np.testing.assert_array_equal(old, actual)
            on = b["keep_s"].astype(bool)
            targets, _ = R.source_targets(b["source_xyz"])
            targets[~on] = (37, 17, 12)
            np.testing.assert_array_equal(targets, b["lab"])
            rms = levels(
                {
                    k: b[k]
                    for k in ("spc", "dsp", "rir", "drir", "keep_s", "keep_d", "snr")
                }
            )
            table.append(
                np.column_stack(
                    (
                        on,
                        b["keep_d"],
                        b["snr"],
                        *map(np.asarray, rms),
                        b["noise_index"],
                        b["noise_crop_start"],
                    )
                )
            )
    a = np.concatenate(table)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "draw-levels.npz",
        rows=a,
        columns=[
            "keep_s",
            "keep_d",
            "snr_db",
            "mix_rms",
            "speech_rms",
            "noise_rms",
            "unscaled_noise_rms",
            "noise_id",
            "noise_crop",
        ],
    )
    stats = {}
    for s, d, name in (
        (1, 0, "clean"),
        (1, 1, "mixed"),
        (0, 1, "distractor"),
        (0, 0, "silence"),
    ):
        v = a[(a[:, 0] == s) & (a[:, 1] == d)]
        positive = (v[:, 4] > 0) & (v[:, 5] > 0)
        stats[name] = dict(
            n=len(v),
            mix_exact_zero=int((v[:, 3] == 0).sum()),
            noise_not_mixed=int((v[:, 5] == 0).sum()) if d else None,
            both_audible=int(positive.sum()),
            mix_rms_quantiles=np.percentile(v[:, 3], [0, 5, 50, 95, 100]).tolist(),
            realized_snr_db=np.percentile(
                20 * np.log10(v[positive, 4] / v[positive, 5]), [0, 50, 100]
            ).tolist()
            if positive.any()
            else None,
        )
    R.write_json(
        out / "summary.json",
        dict(
            n=len(a),
            all_three_labels_verified=len(a),
            replayed_draws=len(a),
            stats=stats,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
