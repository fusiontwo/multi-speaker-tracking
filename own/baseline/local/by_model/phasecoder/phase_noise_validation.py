"""Measure audible dropout outcomes and held-out detection separately from azimuth prediction."""

import json
import sys
from pathlib import Path
import jax
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import R, OUT, save
import phase_recovery_panels as P
from phase_acoustic_study import controlled, curve, match
from phase_real_system import training_predictors
from phase_system import decisions, components, model_pair, probs


def training():
    ctx = R.build(R.SMALL)
    hp, g, _, rest, u = ctx
    f = R.make_fns(g, rest, hp, u)
    train, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(57, 640))
    esc = R.load_esc({1, 2, 3, 4})
    bank = {}
    labels = np.array([R.NO_AZ, R.NO_EL, R.NO_DI])
    mag = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    for i in range(128):
        rng = np.random.default_rng([198202, i])
        c = int(rng.integers(3, 9))
        b = R.assemble(rng, c, 64, train, pool, esc, label_rir_support=True)
        s = b["keep_s"].astype(bool)
        d = b["keep_d"].astype(bool)
        assert np.all(b["lab"][~s] == labels) and np.all(b["lab"][s] != labels)
        w = np.asarray(f["wave"](R.to_device(b)))
        x = np.asarray(mag(w))[:, :, :, :c]
        vals = np.stack(
            [
                np.sqrt((w**2).mean((1, 2))),
                abs(w).max((1, 2)),
                x.mean((1, 2, 3)),
                (abs(w) > 1).sum((1, 2)),
            ],
            axis=1,
        )
        for tag, mask in [
            ("clean", s & ~d),
            ("speech_distractor", s & d),
            ("distractor_only", ~s & d),
            ("silence", ~s & ~d),
        ]:
            bank.setdefault(tag, []).append(vals[mask])
    result = {}
    for tag, rows in bank.items():
        v = np.concatenate(rows)
        result[tag] = dict(
            n=len(v),
            exact_zero=int((v[:, 0] == 0).sum()),
            over_fullscale_samples=int(v[:, 3].sum()),
            rms_percentiles=np.percentile(v[:, 0], [5, 50, 95]).tolist(),
            peak_percentiles=np.percentile(v[:, 1], [5, 50, 95]).tolist(),
            official_mean_stft_magnitude_percentiles=np.percentile(v[:, 2], [5, 50, 95]).tolist(),
        )
    assert result["silence"]["n"] == result["silence"]["exact_zero"]
    return result


def diagnostics():
    run = training_predictors()
    store = {}
    targets = []
    groups = []
    for w, c, t, _, kind, _, _ in controlled("holdout"):
        out = jax.device_get(run(w, c.astype("f4"), R.mpe_batch(c).astype("f4")))
        for k, v in out.items():
            store.setdefault(k, []).append(v)
        targets.append(t)
        groups.append(kind)
    t, group = map(np.concatenate, (targets, groups))
    active = np.isfinite(t).any(1)
    result = {}
    for k, parts in store.items():
        a = np.concatenate(parts)
        p = softmax(a, axis=1)
        q = softmax(a[:, :37], axis=1)
        native = a.argmax(1) != 37
        angle = a[:, :37].argmax(1) * 10 - 180
        err = np.min(
            np.where(np.isfinite(t), abs((angle[:, None] - t + 180) % 360 - 180), np.inf), axis=1
        )
        result[k] = {}
        for name, mask in [("all", np.ones(len(t), bool))] + [(g, group == g) for g in np.unique(group)]:
            s = active & mask
            d = ~active & mask
            em = s & native

            def mean(v):
                return float(np.mean(v)) if v.size else None

            entropy = -(q * np.log(np.maximum(q, 1e-30))).sum(1)
            result[k][name] = dict(
                active=int(s.sum()),
                negative=int(d.sum()),
                p_none_active=mean(p[s, 37]),
                p_none_noise=mean(p[d, 37]),
                direction_entropy=mean(entropy[s]),
                direction_only_acc=mean(err[s] <= 10),
                emitted_speech_acc=mean(err[em] <= 10),
                all_speech_hits=mean((err[s] <= 10) & native[s]),
                native_coverage=mean(native[s]),
                native_fpr=mean(native[d]),
                sum_coverage=mean(p[s, 37] < 0.5),
                sum_fpr=mean(p[d, 37] < 0.5),
            )
        result[k]["presence_curve"] = curve(1 - p[:, 37], active)
    np.savez_compressed(
        OUT / "noisy-validation.npz",
        truth=t,
        kind=group,
        **{k: np.concatenate(v) for k, v in store.items()},
    )
    return result


def bootstrap(split="holdout"):
    cfg = json.loads((OUT / "calibration.json").read_bytes())
    scale = json.loads((P.OUT / "spatial-readout.json").read_bytes())["scale"]
    with np.load(OUT / f"acoustics-{split}.npz") as f:
        z = dict(f)
    n = np.isfinite(z["t"]).sum(1)
    cnt = decisions(z["z"], z["vad"], cfg)
    scores = components(z["a"], z["b"], z["z"], scale)
    stats = {}
    rng = np.random.default_rng(33851)
    eligible = (z["kind"] == "stream_overlay") if split == "holdout" else np.ones(len(n), bool)
    for mode, ct in [("oracle", n), ("estimated", cnt)]:
        for name, model in [
            ("C_minus_B", ("small_physics", "physics")),
            ("E_minus_D", ("release_physics", "release")),
        ]:
            rows = []
            for rec in np.unique(z["rec"][eligible]):
                mask = eligible & (z["rec"] == rec)
                a, b = [
                    match(scores[k][mask], ct[mask], z["t"][mask], z["quiet"][mask], z["valid"][mask])
                    for k in model
                ]
                rows.append(
                    [a["any_hit"] - b["any_hit"], a["active"], a["two_both"] - b["two_both"], a["two"]]
                )
            arr = np.array(rows)
            boot = arr[rng.integers(len(arr), size=(10000, len(arr)))].sum(1)
            total = arr.sum(0)
            stats[mode + "_" + name] = {
                k: dict(
                    delta_pp=100 * total[i] / total[i + 1],
                    ci95_pp=np.percentile(100 * boot[:, i] / boot[:, i + 1], [2.5, 97.5]).tolist(),
                )
                for k, i in [("any_active", 0), ("two_both", 2)]
            }
    return stats


def amplitude():
    hp, *_, u = R.build(R.SMALL)
    core, big, _ = model_pair()
    w, c, *_ = next(controlled("holdout"))
    c = c.astype("f4")
    m = R.mpe_batch(c).astype("f4")
    feat = jax.jit(lambda q: u.get_mag_phase_features(q, hparams=hp))
    x = np.asarray(feat(w))
    n = w.shape[-1]
    b = np.asarray(big(w, m))
    out = {}
    for db in (-12, -6, 0, 6, 12):
        g = np.float32(10 ** (db / 20))
        v = np.asarray(feat(w * g))
        lg = np.asarray(big(w * g, m))
        nz = x[:, :, :, :n] > 1e-5
        phase = abs(np.angle(np.exp(1j * (v[:, :, :, n:] - x[:, :, :, n:]))))[nz]
        out[str(db)] = dict(
            mag_scale_max_abs=float(abs(v[:, :, :, :n] - x[:, :, :, :n] * g).max()),
            phase_p99_rad=float(np.percentile(phase, 99)),
            logit_mean_abs=float(abs(lg - b).mean()),
            n_dir_class_changed=int((lg[:, :37].argmax(1) != b[:, :37].argmax(1)).sum()),
            mean_p_none=float(probs(lg)[:, 37].mean()),
            over_fullscale_samples=int((abs(w * g) > 1).sum()),
        )
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-only", action="store_true")
    if not parser.parse_args().paired_only:
        save("training-supervision.json", training())
        save("noisy-validation.json", diagnostics())
        save("gain-sweep.json", amplitude())
    save("paired-ablation.json", bootstrap())
    save("fresh-paired-ablation.json", bootstrap("fresh"))
