"""Separate the implemented noisy objective and dense-head gradients on logged input draws."""

import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np
from flax import nnx
from scipy.special import log_softmax, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reverb_noise import R, SegmentSpeech, digest, load_rooms, public, sample


def run(folder, cache, out):
    step = 8192
    hp, graph, template, rest, utils = public()
    state = folder / f"weights-{step}.npz"
    model = nnx.merge(graph, R.tree_load(state, template), rest)
    loader, spec, _, _ = R.import_official()
    teacher = loader.load_model(checkpoint_path=Path(R.tb.CKPT), hparams=spec.HParams())
    render = R.make_fns(graph, rest, hp, utils)["wave"]
    feature = jax.jit(lambda w: utils.get_mag_phase_features(w, hparams=hp))
    predict = jax.jit(lambda x, m: R.forward_logits(model, x, m))
    targets = jax.jit(lambda x, m: R.forward_logits(teacher, x, m)[:3])
    bank, _ = load_rooms(cache, 192 + 48 * 9, 192)
    lookup = {
        (rid, a + j): (xyz, offsets[j], ir[j])
        for entries in bank.values()
        for rid, a, xyz, offsets, ir in entries
        for j in (0, 1)
    }
    files = R.libri_files("train-clean-100")
    ordered = [files[i] for i in np.random.default_rng(511725).permutation(len(files))]
    speech = SegmentSpeech(ordered[256 * 9 : 256 * 10])
    noise = R.load_esc({1, 2, 3, 4})
    with np.load(folder / "draws-9216.npz") as z:
        expected = z["draws"][:128]
        assert (
            speech.names == z["utterances"].tolist()
            or list(speech.names) == z["utterances"].tolist()
        )
    totals = {}
    redrawn = 0
    for i, record in enumerate(expected):
        b, m, y, draws, ids = sample(step + i, bank, lookup, speech, noise, True)
        np.testing.assert_array_equal(draws, record[:, :6])
        # Restore the actually accepted crop, including any low-power redraw.
        for j, (idx, start) in enumerate(record[:, 6:8].astype(int)):
            if not np.array_equal(ids[j], (idx, start)):
                redrawn += 1
                dry = noise[idx][max(0, start - R.LH + 1) : start + R.FRAME]
                b["dsp"][j].fill(0)
                b["dsp"][j, -len(dry) :] = dry.astype("f4") / 32768
        np.testing.assert_array_equal(y, record[:, 11:14])
        np.testing.assert_array_equal(b["keep_d"], record[:, 8])
        np.testing.assert_allclose(b["snr"], record[:, 9])
        assert np.all(record[b["keep_d"] > 0, 10] > 1e-12)
        clean = render({k: b[k] for k in ("spc", "rir", "keep_s")})
        wave = (
            np.asarray(render(b))
            * (10.0 ** (record[:, 14].astype("f4") / 20))[:, None, None]
        )
        az, dist, el, h = map(np.asarray, predict(feature(wave), m))
        ta, td, te = map(np.asarray, targets(feature(clean), m))
        speech_on = y[:, 0] != 37
        kind = np.where(
            speech_on,
            np.where(b["keep_d"], "mixed", "clean"),
            np.where(b["keep_d"], "distractor", "silence"),
        )
        for name in np.unique(kind):
            ix = kind == name
            row = totals.setdefault(
                name,
                dict(
                    count=0,
                    ce=np.zeros(3),
                    kl=np.zeros(3),
                    grad=[np.zeros((h.shape[1] + 1, n)) for n in (38, 18, 13)],
                    none=np.zeros(3),
                    silent=0,
                ),
            )
            row["count"] += int(ix.sum())
            row["silent"] += int(np.sum(np.max(np.abs(wave[ix]), axis=(1, 2)) == 0))
            embedding = np.column_stack((h[ix], np.ones(ix.sum())))
            for k, (weight, student, ref) in enumerate(
                zip((1, 1, 0.5), (az, el, dist), (ta, te, td))
            ):
                z = student[ix].astype("f8")
                logits = log_softmax(z, axis=1)
                prob = np.exp(logits)
                lab = y[ix, k]
                pred = prob.copy()
                pred[np.arange(len(lab)), lab] -= 1
                row["none"][k] += np.sum(z.argmax(1) == z.shape[1] - 1)
                row["ce"][k] -= weight * logits[np.arange(len(lab)), lab].sum()
                if name in ("clean", "mixed"):
                    q = log_softmax(ref[ix, :-1] / 2, axis=1)
                    log_p = log_softmax(z[:, :-1] / 2, axis=1)
                    row["kl"][k] += 2 * weight * np.sum(np.exp(q) * (q - log_p))
                    pred[:, :-1] += np.exp(log_p) - np.exp(q)
                row["grad"][k] += weight * (embedding.T @ pred)
    n = sum(row["count"] for row in totals.values())
    for row in totals.values():
        row["mean_dense_gradient_norms"] = [
            float(np.linalg.norm(g) / row["count"]) for g in row.pop("grad")
        ]
        row["weighted_loss_contribution"] = float(
            (row["ce"].sum() + row["kl"].sum()) / n
        )
        for k in ("ce", "kl", "none"):
            row[k] = (row[k] / row["count"]).tolist()
    out.write_text(
        json.dumps(
            dict(
                checkpoint=digest(state),
                start=step,
                actual_windows=n,
                scope="fixed start weights on 128 consecutive actual B32 modified noisy updates; per-head CE + teacher KL; gradient includes dense kernel and bias",
                restored_redraw_windows=redrawn,
                types=totals,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "cache", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.folder, a.cache, a.output)
