"""Render four acoustic conditions with disjoint training and evaluation assets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_activity_decoder import activity_worker, KINDS
from phase_reference import public
from phase_room_continue import R, digest
from phase_short_speech import features


def run(a):
    hp, g, _, r, u = public()
    render = R.make_fns(g, r, hp, u)["wave"]
    bank = R.Window()
    bank.keys = [0]
    path = a.rooms or R.VALBANK
    bank.shards = {0: R.load_shard(path)}
    bank.counts = [len(bank.shards[0]["room"])]
    if a.split == "train":
        assert a.rooms and path.resolve() != R.VALBANK.resolve()
        files = R.train_pool_files(a.seed, 320)
    elif a.split == "test":
        assert a.rooms
        all_files = R.libri_files("test-clean")
        ix = np.random.default_rng(a.seed).choice(len(all_files), 160, replace=False)
        files = [all_files[i] for i in ix]
    else:
        assert a.rooms is None
        files = R.val_pool_files(160)
    speech = R.load_pool(files)
    folds = [1, 2, 3, 4] if a.split == "train" else [5]
    noise = R.load_esc(set(folds))
    rows = []
    redraws = []
    with activity_worker(a.vad_python, a.detector) as detect:
        for i in range(a.batches):
            b = R.assemble(
                np.random.default_rng([a.seed, i]),
                3 + i % 6,
                16,
                bank,
                speech,
                noise,
                label_rir_support=True,
                source_metadata=True,
            )
            if a.require_components:
                from phase_valid_components import ensure_components

                redraws.extend(ensure_components(b, render, speech, noise, a.seed, i))
            mono = []
            masks = []
            for kind, s, d in zip(KINDS, (1, 1, 0, 0), (0, 1, 1, 0), strict=True):
                ctx = {k: b[k] for k in ("spc", "rir", "dsp", "drir", "snr")}
                ctx.update(keep_s=np.full(16, s, "f4"), keep_d=np.full(16, d, "f4"))
                wave = np.asarray(render(ctx))
                if kind == "clean":
                    supported = np.any(wave != 0, axis=(1, 2))
                mono.append(wave[:, :, 0])
                masks.append(supported & bool(s))
            x = np.concatenate(mono)
            vad = detect(x)
            rows.append(
                (features(x, vad), np.concatenate(masks), np.sqrt((x * x).mean(1)))
            )
    x, y, rms = map(np.concatenate, zip(*rows, strict=True))
    kinds = np.tile(np.repeat(KINDS, 16), a.batches)
    vad_replay_max_error = None
    if a.align:
        with np.load(a.align) as z:
            np.testing.assert_array_equal(z["kind"], kinds)
            np.testing.assert_array_equal(z["supported"], y)
            vad_replay_max_error = float(abs(z["vad_p"] - x[:, -1]).max())
            np.testing.assert_array_equal(z["vad_p"] >= 0.5, x[:, -1] >= 0.5)
            np.testing.assert_allclose(z["vad_p"], x[:, -1], rtol=0, atol=1e-3)
    np.savez_compressed(a.output, x=x, y=y, kind=kinds, rms=rms)
    a.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                split=a.split,
                seed=a.seed,
                batches=a.batches,
                files=[p.stem for p in files],
                esc_folds=folds,
                bank_sha256=digest(path),
                vad_sha=digest(a.detector),
                room_ids=np.unique(bank.shards[0]["room"]).tolist(),
                aligned_sha=digest(a.align) if a.align else None,
                vad_replay_max_error=vad_replay_max_error,
                features_sha=digest(a.output),
                require_components=a.require_components,
                component_redraws=redraws,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("vad_python", type=Path)
    p.add_argument("detector", type=Path)
    p.add_argument("--split", choices=["train", "dev", "test"], required=True)
    p.add_argument("--rooms", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--batches", type=int, default=24)
    p.add_argument("--align", type=Path)
    p.add_argument("--require-components", action="store_true")
    run(p.parse_args())
