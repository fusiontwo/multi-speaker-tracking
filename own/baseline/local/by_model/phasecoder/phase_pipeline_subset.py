"""Controlled noncoplanar six-microphone subset and single-factor transfer panels."""

import hashlib
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import FS, R, save, direct_filter, convolution, circular


def excerpts():
    book = {}
    for split, label in [("train-clean-100", "train"), ("dev-clean", "speaker")]:
        files = R.libri_files(split)
        rng = np.random.default_rng(131210)
        for speaker in rng.permutation(sorted({p.parent.parent.name for p in files})):
            found = []
            for p in [f for f in files if f.parent.parent.name == speaker]:
                speech, rate = sf.read(p, dtype="float32")
                assert rate == FS and speech.ndim == 1
                # A contiguous voiced 250 ms with enough leading context for all paired paths.
                for start in range(FS, len(speech) - 4000, 4000):
                    segment = speech[start - 1000 : start + 4000]
                    if min(np.sqrt(np.mean(x * x)) for x in np.array_split(segment, 5)) > 0.015:
                        dry = np.zeros(R.CTX, "f4")
                        ctx = speech[max(0, start - R.LH + 1) : start + 4000]
                        dry[-len(ctx) :] = ctx
                        found.append(
                            (
                                dry,
                                dict(
                                    utterance=p.stem,
                                    speaker=str(speaker),
                                    start=start,
                                    pcm_sha256=hashlib.sha256(dry.tobytes()).hexdigest(),
                                ),
                            )
                        )
                        break
                if len(found) == 4:
                    break
            if len(found) == 4:
                book[label] = found
                break
        assert label in book
    return book


def layout(seed):
    rng = np.random.default_rng(seed)
    xyz = rng.normal(size=(6, 3))
    xyz -= xyz.mean(0)
    return 0.08 * xyz / np.linalg.norm(xyz, axis=1).max()


def room_filter(xyz, source, dimensions, reflection):
    center = np.array([3.0, 3.0, 1.5])
    direct = direct_filter(xyz, source)
    impulses = [direct]
    if reflection:
        for axis in range(3):
            for wall in [0, dimensions[axis]]:
                image = source.copy()
                image[axis] = 2 * (wall - center[axis]) - source[axis]
                impulses.append(reflection * direct_filter(xyz, image))
    total = np.zeros((len(xyz), max(x.shape[1] for x in impulses)), "f4")
    for h in impulses:
        total[:, : h.shape[1]] += h
    return total


PANELS = (
    "train",
    "utterance",
    "azimuth",
    "distance",
    "spacing",
    "wiring",
    "array",
    "room_anchor",
    "new_room",
    "new_rir",
    "speaker",
    "distractor",
    "development",
)


def make_bank():
    pool = excerpts()
    esc = R.load_esc({5})
    noise = (
        np.asarray(
            next(x for x in esc if len(x) >= R.CTX and np.std(x[: R.CTX]) > 200)[: R.CTX], "f4"
        )
        / 32768
    )
    arrays = {k: layout(k) for k in [861, 927]}
    bank = {}
    manifest = {}
    for panel in PANELS:
        xyzs = []
        waves = []
        targets = []
        truth = []
        entries = []
        for i in range(64):
            idx = i % 2
            new = panel == "development"
            az = -160 + 40 * (i // 8) + (20 if panel == "azimuth" or new else 0)
            el = (-22.5, 22.5)[i // 4 % 2]
            distance = (0.64, 1.71)[i // 2 % 2] + (0.54 if panel == "distance" or new else 0)
            a, e = np.radians([az, el])
            src = distance * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            xyz = arrays[927 if panel == "array" or new else 861].copy()
            if panel == "spacing":
                xyz *= 0.7
            if panel == "wiring":
                xyz = xyz[[2, 5, 0, 4, 1, 3]]
            group = "speaker" if panel == "speaker" or new else "train"
            dry, meta = pool[group][idx + 2 * (panel == "utterance")]
            dims = [6, 7.2 if panel == "new_room" or new else 6, 3.2]
            reflection = (
                0.65
                if panel == "new_rir"
                else 0.4
                if panel in ("room_anchor", "new_room", "development")
                else 0
            )
            h = room_filter(xyz, src, dims, reflection)
            w = convolution(dry, h)
            if panel == "distractor":
                wn = convolution(noise, direct_filter(xyz, np.array([0.2, -1.1, 0.2])))
                w += wn * np.sqrt(np.mean(w * w) / np.mean(wn * wn))  # 0 dB
            y, t = R.source_targets(src[None])
            xyzs.append(xyz)
            waves.append(w)
            targets.append(y[0])
            truth.append(t[0])
            entries.append(
                dict(
                    **meta,
                    xyz=xyz.tolist(),
                    src=src.tolist(),
                    target=y[0].tolist(),
                    dimensions=dims,
                    reflection=reflection,
                    wave_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                )
            )
        bank[panel] = tuple(map(np.asarray, (waves, xyzs, targets, truth)))
        manifest[panel] = entries
    np.testing.assert_allclose(
        bank["train"][0][:, :, [2, 5, 0, 4, 1, 3]], bank["wiring"][0], atol=1e-7
    )
    return bank, manifest


def score(logits, y, t):
    from scipy.special import logsumexp

    a, e, d = map(np.asarray, logits)
    ce = [logsumexp(z, axis=1) - z[np.arange(len(y)), y[:, j]] for j, z in enumerate([a, e, d])]
    pred = a[:, :37].argmax(1)
    err = circular(pred * 10 - 180, t[:, 0])
    active = a.argmax(1) != 37
    # Pair only waveforms sharing excerpt/elevation/distance, separated by an azimuth step.
    rolled = np.roll(a, 8, axis=0)
    return dict(
        loss=float(np.mean(ce[0] + ce[1] + 0.5 * ce[2])),
        head_ce=[float(h.mean()) for h in ce],
        native_histogram=np.bincount(a.argmax(1), minlength=38).tolist(),
        no_source=int(np.sum(~active)),
        hits=int(np.sum(err <= 10)),
        acc10=float(np.mean(err <= 10)),
        all_active_hits=float(np.mean((err <= 10) & active)),
        mae=float(err.mean()),
        coverage=float(active.mean()),
        azimuth_exact=float(np.mean(a.argmax(1) == y[:, 0])),
        elevation_exact=float(np.mean(e.argmax(1) == y[:, 1])),
        distance_exact=float(np.mean(d.argmax(1) == y[:, 2])),
        azimuth_classes=int(len(np.unique(pred))),
        angle_pair_logit_rms=float(np.sqrt(np.mean((a - rolled) ** 2))),
        angle_pair_changed=float(np.mean(pred != np.roll(pred, 8))),
    )


def controls(bank):
    import jax
    from phase_spatial_feature import spectrum
    from phase_reference import WEIGHTS, public
    import phase_recovery_panels as P
    from phase_scratch import forward
    from flax import nnx

    hp, _, _, _, u = public()
    hp6, g6, p6, r6, _ = R.build(R.MEDIUM, seed=712)
    _, gs, ps, rs, _ = public()
    models = [
        (gs, P.load_params(WEIGHTS / "reference.npz", ps), rs, "reference"),
        (g6, P.load_params(WEIGHTS / "medium.npz", p6), r6, "medium"),
    ]

    @jax.jit
    def run(w, c, m):
        x = u.get_mag_phase_features(w, hparams=hp)
        return spectrum(x, c), [forward(nnx.merge(g, p, r), x, m, k) for g, p, r, k in models]

    train_hist = np.bincount(bank["train"][2][:, 0], minlength=37)
    majority = train_hist.argmax() * 10 - 180
    result = {}
    for panel, (w, c, y, t) in bank.items():
        z, models_out = jax.device_get(run(w, c.astype("f4"), R.mpe_batch(c).astype("f4")))
        physics = z.argmax(1) * 10 - 180

        def clipped_error(a):
            err = circular(a, t[:, 0])
            return dict(acc10=float(np.mean(err <= 10)), mae=float(np.mean(err)))

        union = circular(np.arange(-180, 180, 10)[None, :], t[:, 0, None])
        result[panel] = dict(
            n=len(w),
            label_histogram=np.bincount(y[:, 0], minlength=37).tolist(),
            uniform_36=dict(acc10=float(np.mean(union <= 10)), mae=float(np.mean(union))),
            empirical_train_prior=dict(
                acc10=float(
                    np.mean(
                        (circular(np.arange(-180, 181, 10)[None, :], t[:, 0, None]) <= 10)
                        @ train_hist
                        / train_hist.sum()
                    )
                )
            ),
            zero=clipped_error(0),
            majority=clipped_error(majority),
            shuffled_physics=clipped_error(
                physics[np.random.default_rng(131514).permutation(len(w))]
            ),
            physics=clipped_error(physics),
            small_12288=score(models_out[0], y, t),
            medium_4096=score(models_out[1], y, t),
        )
    return result


if __name__ == "__main__":
    bank, manifest = make_bank()
    save("subset-manifest.json", manifest)
    save("subset-controls.json", controls(bank))
