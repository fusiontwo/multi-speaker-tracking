"""Independently estimate bearings from STFT phase and test classifier/activity counterfactuals."""

import sys
from pathlib import Path
import jax
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R

sys.path.insert(0, str(P.BASE / "audit/sprint-20261208"))
from phase_room_readout import phase_direction


def run():
    ctx = R.build(R.SMALL)
    hp, graph, init, rest, u = ctx
    data, physical = P.collect(ctx, 128)
    fn = P.record_function(graph, rest, hp, u)
    windows, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(16, 512))
    rng = np.random.default_rng([20261211, 8192])
    c = int(rng.integers(3, 9))
    b = R.assemble(
        rng,
        c,
        128,
        windows,
        pool,
        R.load_esc({1, 2, 3, 4}),
        label_rir_support=True,
        source_metadata=True,
    )
    f = R.make_fns(graph, rest, hp, u)
    wav = np.asarray(f["wave"](R.to_device(b)))
    data["actual_noisy_first_microbatch"] = (wav, b["mics"], b["lab"], b["truth"][:, 0])
    models = {"yaw": P.PARENT, "final": P.FINAL}
    ck = P.BASE / "audit/followup-20261205/phase-curriculum"
    for name in ("k1", "k2", "k4"):
        models[name] = ck / (name + "-endpoint.npz")
    result = {}
    stats = {}
    evidence = {}
    zero = {}
    for k, path in models.items():
        p = P.load_params(path, init)
        stats[k] = {}
        for name, (w, xyz, lab, truth) in data.items():
            if k not in ("yaw", "final") and name not in ("new_room4", "known_yaw", "new_array"):
                continue
            geo = R.mpe_batch(xyz).astype("f4")
            chunks = [
                jax.device_get(fn(p, w[i : i + 32], geo[i : i + 32])) for i in range(0, len(w), 32)
            ]
            az, di, el, h, _ = jax.tree.map(lambda *v: np.concatenate(v), *chunks)
            active = np.isfinite(truth)
            mean = h[active].mean(0)
            kernel = np.asarray(p["dense_azimuth"]["kernel"][...])
            bias = np.asarray(p["dense_azimuth"]["bias"][...])
            np.testing.assert_allclose(az, h @ kernel + bias, atol=1e-4, rtol=1e-4)
            full = P.score(az, truth)
            probs = softmax(az, axis=1)
            binary = np.where(probs[:, :37].sum(1) > probs[:, 37], probs[:, :37].argmax(1), 37)
            hit = np.abs(((probs[:, :37].argmax(1) * 10 - 180) - truth + 180) % 360 - 180) <= 10
            stats[k][name] = dict(
                native=full,
                mean_latent_top=int((mean @ kernel + bias)[:37].argmax()),
                bias_top=int(bias[:37].argmax()),
                centered_latent=P.score((h - mean) @ kernel + bias, truth),
                binary_coverage=100 * float((binary[active] != 37).mean()),
                binary_all_acc10=100 * float(((binary[active] != 37) & hit[active]).mean()),
                binary_silent_fp=100 * float((binary[~active] != 37).mean())
                if (~active).any()
                else None,
            )
            if k == "final":
                features = np.asarray(u.get_mag_phase_features(w, hparams=hp))
                estimates = phase_direction(features[active], xyz[active])
                err = np.abs((estimates - truth[active] + 180) % 360 - 180)
                centered = xyz - xyz.mean(1, keepdims=True)
                dist = np.linalg.norm(centered[:, :, None, :] - centered[:, None, :, :], axis=-1)
                ij = np.triu_indices(xyz.shape[1], 1)
                result[name] = dict(
                    active=int(active.sum()),
                    physical_mae=float(err.mean()),
                    physical_acc10=float(100 * np.mean(err <= 10)),
                    diameter_m=np.percentile(dist.max((1, 2)), [0, 50, 100]).tolist(),
                    pair_spacing_m=np.percentile(dist[:, ij[0], ij[1]], [0, 50, 100]).tolist(),
                    active_target_hist=np.bincount(lab[:, 0], minlength=38).tolist(),
                )
                evidence[name + "_physical"] = estimates
                evidence[name + "_ground_truth"] = truth[active]
                if name == "actual_noisy_first_microbatch":
                    for key, v in dict(
                        logits=az,
                        probs=probs,
                        target=lab,
                        mics=xyz,
                        source_xyz=b["source_xyz"],
                        rms=np.sqrt((w**2).mean((1, 2))),
                    ).items():
                        evidence["noisy_" + key] = v
    cu, mh, _, ut = R.import_official()
    big = mh.HParams()
    from flax import nnx

    g, w, s = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=big), nnx.Param, ...)
    native = P.record_function(g, s, big, ut)
    for count in (4, 7):
        xyz = np.random.default_rng(769 + count).normal(size=(16, count, 3)) * 0.025
        wave = np.zeros((16, 4000, count), "f4")
        for model, fn, p in [
            ("release6m", native, w),
            ("small", P.record_function(graph, rest, hp, u), P.load_params(P.FINAL, init)),
        ]:
            prob = softmax(P.get_logits(fn, p, wave, xyz), axis=1)
            zero[f"{model}_{count}"] = dict(
                n=len(prob),
                native_fp=int((prob.argmax(1) != 37).sum()),
                binary_fp=int((prob[:, 37] < 0.5).sum()),
                mean_none=float(prob[:, 37].mean()),
            )
    np.savez_compressed(P.OUT / "physical-rows.npz", **evidence)
    P.dump(
        "physical.json",
        dict(
            physical=result,
            models=stats,
            exact_zero=zero,
            checkpoints={k: P.sha(v) for k, v in models.items()},
        ),
    )


if __name__ == "__main__":
    run()
