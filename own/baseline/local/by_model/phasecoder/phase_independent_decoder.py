"""Frozen independent decoder ablation on RSL and disjoint room/speaker streams."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay
from phase_decode import presence_counts
import phasecoder_1p5m_retrain_20261202 as R

OUT = replay.BASE / "audit/small-recovery-20261211"


def metrics(angle, emit, truth, quiet):
    count = np.isfinite(truth).sum(axis=1)
    error = np.min(
        np.where(np.isfinite(truth), np.abs((angle[:, None] - truth + 180) % 360 - 180), np.inf), axis=1
    )

    def part(mask):
        emitted = mask & emit
        hits = emitted & (error <= 10)

        def pct(n, d):
            return float(100 * n / d) if d else None

        return dict(
            active=int(mask.sum()),
            emitted=int(emitted.sum()),
            hits=int(hits.sum()),
            coverage=pct(emitted.sum(), mask.sum()),
            all_acc10=pct(hits.sum(), mask.sum()),
            conditional_acc10=pct(hits.sum(), emitted.sum()),
            mae=float(error[emitted].mean()) if emitted.any() else None,
            reference_sources=int(count[mask].sum()),
            source_hits=int(hits.sum()),
        )

    return dict(
        all=part(count > 0),
        one=part(count == 1),
        multiple=part(count > 1),
        quiet=int(quiet.sum()),
        false_alarms=int((quiet & emit).sum()),
    )


def score(raw, gain, truth, quiet):
    return {
        name: metrics(
            10 * p[:, :37].argmax(1) - 180,
            presence_counts(p).astype(bool) if binary else p.argmax(1) != 37,
            truth,
            quiet,
        )
        for name, p, binary in [
            ("official", raw, False),
            ("gain", gain, False),
            ("binary", raw, True),
            ("gain_binary", gain, True),
        ]
    }


def run(small=None):
    import jax
    import jax.numpy as jnp
    from flax import nnx

    cu, mh, _, ut = R.import_official()
    hp = mh.HParams()
    if small:
        model, hp, _ = R.load_trained_model(small)
    else:
        model = cu.load_model(checkpoint_path=R.tb.CKPT, hparams=hp)
    graph, weights, rest = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def infer(w, geo):
        return jax.nn.softmax(
            R.forward_logits(
                nnx.merge(graph, weights, rest), ut.get_mag_phase_features(w, hparams=hp), geo
            )[0],
            axis=1,
        )

    def forward(wave, xyz):
        n = len(wave)
        geo = jnp.asarray(R.mpe_batch(xyz[None]).astype("f4"))
        return np.concatenate(
            [
                np.asarray(
                    infer(
                        np.pad(
                            wave[i : i + 16], ((0, max(0, 16 - len(wave[i : i + 16]))), (0, 0), (0, 0))
                        ),
                        geo,
                    )
                )[: min(16, n - i)]
                for i in range(0, n, 16)
            ]
        )

    out = {}
    rows = {}
    source = R.OUT.parent / "phasecoder-research-20261130"
    for split in ("config", "holdout"):
        collected = []
        roster = []
        meta = json.loads((source / ("synthetic-" + split) / "streams.json").read_bytes())
        by_file = {row["file"]: row for row in meta["streams"]}
        for path in sorted((source / ("synthetic-" + split)).glob("stream*.npz")):
            with np.load(path) as z:
                w = z["audio"]
                active = z["mask"].astype(bool)
                seg = z["segment"]
                xyz = z["mic_coordinates_m"]
                az = z["azimuth_deg"]
            row = by_file[path.name]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
            speakers = np.array([Path(u["file"]).parent.parent.name for u in row["utterances"]])
            np.testing.assert_allclose(az, [u["azimuth_deg"] for u in row["utterances"]], atol=0.0001)
            n = len(w) // 4000
            frames = w[: 4000 * n].reshape(n, 4000, -1)
            masks = np.stack(
                [(active & (seg == j))[: 4000 * n].reshape(n, 4000).mean(1) for j in range(len(az))],
                axis=1,
            )
            # Add a delayed copy of a different utterance in the same room; keep only distinct-source overlaps for their stratum.
            start = np.flatnonzero(seg == 1)[0] - np.flatnonzero(seg == 0)[0]
            shift = max(1, round(start / 4000))
            for variant in ("single", "overlay"):
                wave = frames.copy()
                frac = masks.copy()
                ever = masks > 0
                if variant == "overlay":
                    wave[shift:] += frames[:-shift]
                    frac[shift:] = np.maximum(frac[shift:], masks[:-shift])
                    ever[shift:] |= masks[:-shift] > 0
                power = (wave.astype("f8") ** 2).mean((1, 2))
                gains = replay.evaluation.rs.causal_gain_db(power, 20)
                truth = np.where(frac >= 2 / 3, az[None, :], np.nan)
                raw = forward(wave, xyz)
                adj = forward(wave * np.power(10, gains / 20).astype("f4")[:, None, None], xyz)
                distinct = (
                    np.stack(
                        [
                            ((frac >= 2 / 3)[:, speakers == speaker]).any(1)
                            for speaker in np.unique(speakers)
                        ],
                        axis=1,
                    ).sum(1)
                    >= 2
                )
                collected.append(
                    (
                        raw,
                        adj,
                        truth,
                        ~ever.any(1),
                        np.full(n, variant),
                        distinct,
                        np.full(n, row["geometry"]),
                        np.full(n, row["index"]),
                    )
                )
            roster.append([path.name, hashlib.sha256(path.read_bytes()).hexdigest()])
        raw, adj, truth, quiet, variant, distinct, geometry, recording = map(
            np.concatenate, zip(*collected)
        )
        out[split] = {
            v: score(raw[variant == v], adj[variant == v], truth[variant == v], quiet[variant == v])
            for v in ("single", "overlay")
        }
        eligible = (variant == "overlay") & distinct
        out[split]["distinct_speakers"] = score(
            raw[eligible], adj[eligible], truth[eligible], quiet[eligible]
        )
        out[split]["overlay_by_geometry"] = {}
        for kind in np.unique(geometry):
            m = (variant == "overlay") & (geometry == kind)
            out[split]["overlay_by_geometry"][kind] = score(raw[m], adj[m], truth[m], quiet[m])
        for key, value in dict(
            raw=raw,
            gain=adj,
            truth=truth,
            quiet=quiet,
            overlay=variant == "overlay",
            distinct_speakers=distinct,
            geometry=geometry,
            recording=recording,
        ).items():
            rows[split + "_" + key] = value
        out[split]["streams"] = roster
        settings = json.loads((source / f"synthetic-{split}-settings.json").read_bytes())
        out[split]["settings"] = settings
    assert set(out["config"]["settings"]["speakers"]).isdisjoint(out["holdout"]["settings"]["speakers"])
    out["exact_silence"] = {}
    for c in (4, 7):
        xyz = np.random.default_rng(769 + c).normal(size=(c, 3)) * 0.025
        probs = forward(np.zeros((16, 4000, c), "f4"), xyz)
        out["exact_silence"][str(c)] = dict(
            n=16,
            native_false=int((probs.argmax(1) != 37).sum()),
            binary_false=int(presence_counts(probs).sum()),
            mean_p_none=float(probs[:, 37].mean()),
        )
    for split in () if small else ("dev", "test"):
        with np.load(replay.ARCHIVE / "rsl" / f"rsl-{split}.npz") as z:
            counts = z["webrtc_counts"][:, 0]
            out["rsl_" + split] = score(
                z["post__raw"],
                z["post__gain"],
                np.where(counts[:, None] >= 17, z["truth_deg"][:, None], np.nan),
                counts == 0,
            )
    np.savez_compressed(OUT / ("small-stream-rows.npz" if small else "decoder-stream-rows.npz"), **rows)
    (OUT / ("small-matched-streams.json" if small else "decoder.json")).write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", type=Path)
    run(parser.parse_args().small)
