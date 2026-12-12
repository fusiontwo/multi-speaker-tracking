"""Localize collapse across the native front end, attention blocks, latent vector, and classifier."""

import argparse
from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R


def derivatives(weights, graph, rest, hp, u, panel):
    w, xyz, lab, truth = panel
    x = u.get_mag_phase_features(jnp.asarray(w), hparams=hp)
    g = R.mpe_batch(xyz).astype("f4")
    labels = jnp.asarray(lab)

    def components(params):
        az, di, el, _ = R.forward_logits(nnx.merge(graph, params, rest), x, g)
        la = optax.softmax_cross_entropy_with_integer_labels(az, labels[:, 0])
        active = labels[:, 0] != 37
        ld = optax.softmax_cross_entropy_with_integer_labels(di, labels[:, 2])
        le = optax.softmax_cross_entropy_with_integer_labels(el, labels[:, 1])
        direction = optax.softmax_cross_entropy_with_integer_labels(
            az[:, :37], jnp.minimum(labels[:, 0], 36)
        )
        direction = jnp.where(active, direction, 0.0)
        return jnp.stack(
            [
                la.mean(),
                le.mean(),
                ld.mean(),
                jnp.where(active, la, 0.0).mean(),
                jnp.where(~active, la, 0.0).mean(),
                direction.mean(),
                (la - direction).mean(),
            ]
        )

    value, vjp = jax.vjp(components, weights)
    result = {}
    for i, k in enumerate(
        ("az", "el", "dist", "az_active", "az_absent", "conditional_direction", "binary_activity")
    ):
        grad = vjp(jax.nn.one_hot(i, 7))[0]
        result[k] = dict(
            loss=float(value[i]),
            model_l2=float(optax.global_norm(grad)),
            az_kernel_l2=float(optax.global_norm(grad["dense_azimuth"]["kernel"])),
            az_bias_l2=float(optax.global_norm(grad["dense_azimuth"]["bias"])),
        )
    np.testing.assert_allclose(value[0], value[5] + value[6], rtol=1e-5)
    return result


def main(intermediates):
    ctx = R.build(R.SMALL)
    hp, graph, init, rest, u = ctx
    data, physical = P.collect(ctx, 128)
    record = P.record_function(graph, rest, hp, u)
    files = {
        "yaw98656": P.PARENT,
        "redrawn99168": P.REDRAWN,
        "final107727": P.FINAL,
    }
    for n, name in [(107360, "adam-107360"), (107616, "adam-107616")]:
        path = intermediates / (name + ".npz")
        if path.is_file():
            files[str(n)] = path
    models = {k: (P.load_params(path, init), record, graph, rest, hp) for k, path in files.items()}
    cu, mh, _, _ = R.import_official()
    medium = mh.HParams()
    gg, pp, ss = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=medium), nnx.Param, ...)
    models["release6m"] = (pp, P.record_function(gg, ss, medium, u), gg, ss, medium)
    stats = {}
    evidence = {}
    grad = {}
    heads = {}
    training_features = {}
    readouts = {}
    shapes = {}
    for model, (p, fn, gd, rs, param) in models.items():
        stats[model] = {}
        grad[model] = {}
        head = p["dense_azimuth"]
        bias = np.asarray(head["bias"].value)
        kernel = np.asarray(head["kernel"].value)
        heads[model] = dict(
            bias=bias.tolist(),
            kernel_column_norm=np.linalg.norm(kernel, axis=0).tolist(),
            bias_top_direction=int(bias[:37].argmax()),
            mean_bias=float(bias.mean()),
        )
        for name, (w, xyz, lab, truth) in data.items():
            geo = R.mpe_batch(xyz).astype("f4")
            parts = [jax.device_get(fn(p, w[i : i + 32], geo[i : i + 32])) for i in range(0, len(w), 32)]
            az, d, e, h, layer = jax.tree.map(lambda *v: np.concatenate(v), *parts)
            prob = softmax(az, axis=1)
            stat = P.score(az, truth)
            stat["without_bias"] = P.score(az - bias, truth)
            centered = h - h.mean(0)
            stat["latent_centered_rms"] = float(np.sqrt(np.mean(centered**2)))
            stat["latent_fraction_varying_logits"] = float(
                np.std(centered @ kernel) / (np.std(az) + 1e-12)
            )
            rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
            rotated = P.get_logits(fn, p, w, xyz @ rot)
            active = np.isfinite(truth)
            move = (rotated[:, :37].argmax(1) - az[:, :37].argmax(1)) * 10
            stat["rotate90_response_acc10"] = float(
                100 * np.mean(np.abs((move[active] - 90 + 180) % 360 - 180) <= 10)
            )
            stat["rotate90_mean_abs_logit_delta"] = float(np.abs(rotated - az).mean())
            stats[model][name] = stat
            if name in ("training", "new_room4", "new_room7"):
                if model in ("final107727", "yaw98656", "redrawn99168"):
                    key = model + "_" + name
                    evidence[key + "_logits"] = az
                    evidence[key + "_prob"] = prob
                    evidence[key + "_targets"] = lab
                    evidence[key + "_active"] = active
                    evidence[key + "_truth"] = truth
                    evidence[key + "_rms"] = np.sqrt((w**2).mean((1, 2)))
                if name in ("training", "new_room4") and model in (
                    "yaw98656",
                    "final107727",
                    "redrawn99168",
                ):
                    grad[model][name] = derivatives(p, gd, rs, param, u, (w, xyz, lab, truth))
                if name in ("training", "new_room4") and model in (
                    "yaw98656",
                    "final107727",
                    "release6m",
                ):
                    embedding = dict(layer, latent=h, azimuth=az)
                    for lvl, features in embedding.items():
                        if name == "training":
                            f = features[active].astype(float)
                            y = np.deg2rad(truth[active])
                            target = np.column_stack([np.cos(y), np.sin(y)])
                            center = f.mean(0)
                            fc = f - center
                            alpha = 0.02 * max(float((fc**2).sum() / len(fc)), 1e-7)
                            coef = fc.T @ np.linalg.solve(
                                fc @ fc.T + alpha * np.eye(len(f)), target - target.mean(0)
                            )
                            training_features[model, lvl] = (center, coef, target.mean(0))
                        else:
                            center, coef, offset = training_features[model, lvl]
                            v = (features[active] - center) @ coef + offset
                            err = np.abs(
                                (np.degrees(np.arctan2(v[:, 1], v[:, 0])) - truth[active] + 180) % 360
                                - 180
                            )
                            readouts.setdefault(model, {})[lvl] = dict(
                                mae=float(err.mean()), acc10=100 * float(np.mean(err <= 10))
                            )
        print(
            model,
            [(k, round(v["coverage"], 1), round(v["all_acc10"], 1)) for k, v in stats[model].items()],
            flush=True,
        )
    for earlier, later in [("yaw98656", "redrawn99168"), ("redrawn99168", "final107727")]:
        a, b = models[earlier][0]["dense_azimuth"], models[later][0]["dense_azimuth"]
        shapes[earlier + "_" + later] = {
            k: float(np.linalg.norm(np.asarray(b[k].value) - np.asarray(a[k].value)))
            for k in ("kernel", "bias")
        }
    np.savez_compressed(P.OUT / "probe-frames.npz", **evidence)
    P.dump(
        "probe.json",
        dict(
            models=stats,
            physical=physical,
            gradients=grad,
            classifier=heads,
            classifier_changes=shapes,
            checkpoint_sha256={k: P.sha(f) for k, f in files.items()},
            cross_room_linear_probes=readouts,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--intermediates",
        type=Path,
        default=P.BASE / "local/by_model/phasecoder/training_runs/recovery-20261211",
    )
    main(parser.parse_args().intermediates)
