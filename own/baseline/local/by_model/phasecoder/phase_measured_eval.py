"""Score measured dEchorate RIRs without per-channel time shifts, and independently score new ladder endpoints."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reverb_ladder import (
    R,
    RUN,
    MODELS,
    speech,
    examples,
    public,
    digest,
    convolution,
    wave_stats,
    rt60,
    phase_direction,
    score,
    fingerprint,
)
from flax import nnx
import jax
import numpy as np
from scipy.signal import resample_poly


def measured(cache, manifest):
    voices = speech()
    for meta in json.loads(manifest.read_text()):
        name = meta["name"]
        room, src, array = re.search(r"room(\d+)_src(\d+)_arr(\d+)", name).groups()
        if digest(cache / (name + ".sofa")) != meta["sha256"]:
            raise ValueError(name)
        with np.load(cache / (name + ".npz")) as z:
            h = resample_poly(z["rir"], 1, 3, axis=1).astype("f4")
            xyz = z["xyz"] - z["xyz"].mean(0)
            offset = z["src"] - z["xyz"].mean(0)
        bearing = float(np.degrees(np.arctan2(offset[1], offset[0])))
        axis = np.degrees(np.arctan2(*(xyz[-1] - xyz[0])[[1, 0]]))
        arrivals = np.linalg.norm(xyz - offset, axis=1) * R.FS / 343
        # A single shared gate about physical time-of-flight; the early/direct ratios are estimates.
        i = max(0, int(np.floor(arrivals.min())) - 16)
        j = int(np.ceil(arrivals.max())) + 16
        late = int(np.ceil(arrivals.min() + 0.05 * R.FS))
        energy = np.square(h.astype("f8")).sum(0)
        ratio = lambda e, f: float(10 * np.log10(max(1e-30, e) / max(1e-30, f)))
        physical = dict(
            distance_m=float(np.linalg.norm(offset)),
            rir_sha256=fingerprint(h),
            rt60_s=rt60(h),
            direct_gate_samples=[i, j],
            early_gate_end=late,
            gated_drr_db=ratio(energy[i:j].sum(), energy[:i].sum() + energy[j:].sum()),
            early_late_db=ratio(energy[:late].sum(), energy[late:].sum()),
            tdoa_samples=(arrivals - arrivals[0]).tolist(),
            reflection_equivalent_deg=float((2 * axis - bearing + 180) % 360 - 180),
        )
        for v in (0, 1, 8, 9):
            dry, utt, speaker, start = voices[v]
            wave = convolution(dry, h)
            yield (
                wave,
                xyz,
                dict(
                    stage=room,
                    room=room,
                    array=array,
                    source=src,
                    voice=v,
                    utterance=utt,
                    speaker=speaker,
                    crop=start,
                    mic=xyz.tolist(),
                    source_offset=offset.tolist(),
                    reference_deg=bearing,
                    source_file=name,
                    wave_sha256=fingerprint(wave),
                    **physical,
                    **wave_stats(wave, xyz),
                ),
            )


def eval_models(out, dataset, paths, original=False):
    hp, g, init, rest, u = public()
    models = {k: nnx.merge(g, R.tree_load(v, init), rest) for k, v in paths.items()}
    if original:
        cu, h, _, _ = R.import_official()
        models["release"] = cu.load_model(
            checkpoint_path=Path(R.tb.CKPT), hparams=h.HParams()
        )
    triples = list(dataset)
    waves, coords, rows = zip(*triples)
    npz = {}
    stages = np.array([r["stage"] for r in rows])
    truth = np.array([r["reference_deg"] for r in rows])
    feature = jax.jit(lambda wave: u.get_mag_phase_features(wave, hparams=hp))
    xs = [
        np.asarray(feature(np.stack(waves[i : i + 16])))
        for i in range(0, len(rows), 16)
    ]
    xyz = [np.stack(coords[i : i + 16]) for i in range(0, len(rows), 16)]
    ms = [R.mpe_batch(a).astype("f4") for a in xyz]
    scores = {}
    for k, model in models.items():

        @jax.jit
        def forward(x, m):
            tr = {}
            az, _, _, h = R.forward_logits(model, x, m, stages=tr)
            return jax.nn.softmax(az), {
                key: v
                for key, v in dict(tr, spatial=h).items()
                if key.startswith("block") or key == "spatial"
            }

        bundles = [forward(x, m) for x, m in zip(xs, ms)]
        p = np.concatenate([entry[0] for entry in bundles])
        npz[k] = p
        scores[k] = {
            s: score(p[stages == s], truth[stages == s]) for s in sorted(set(stages))
        }
        # Preserve paired utterance/room/source identities for independent representation comparisons.
        for layer in bundles[0][1]:
            npz[k + "_" + layer] = np.concatenate([v[layer] for _, v in bundles])
    if original:
        phys = np.concatenate([phase_direction(x, c) for x, c in zip(xs, xyz)])
        npz["physics"] = phys
        scores["physics"] = {}
        for s in sorted(set(stages)):
            m = stages == s
            err = abs((phys[m] - truth[m] + 180) % 360 - 180)
            scores["physics"][s] = dict(
                n=int(m.sum()),
                forced_hits=int((err <= 10).sum()),
                forced_mae=float(err.mean()),
            )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw.npz", truth=truth, **npz)
    (out / "scenes.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    R.write_json(
        out / "scores.json",
        dict(scores=scores, weights={k: digest(p) for k, p in paths.items()}),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--measured", nargs=2, type=Path, metavar=("CACHE", "MANIFEST"))
    ap.add_argument("--extra", nargs=2, action="append", default=[])
    a = ap.parse_args()
    paths = {k: Path(p) for k, p in a.extra}
    if a.measured:
        paths.update(
            {k: RUN / sub / f"weights-{n}.npz" for k, (sub, n) in MODELS.items()}
        )
        data = measured(*a.measured)
    else:
        if not paths:
            ap.error("Supply the new checkpoints with --extra")
        data = examples()
    eval_models(a.output, data, paths, bool(a.measured))
