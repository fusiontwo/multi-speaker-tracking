"""Independent native head scoring and an exact fixed-feature AdamW counterfactual."""

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import R, HERE, CHECKPOINT
from readout import scores


def replay(counts, mu, weights, bias, validate=False):
    logits = mu @ weights + bias
    mw, vw = np.zeros_like(weights), np.zeros_like(weights)
    m, v = np.zeros_like(bias), np.zeros_like(bias)
    nonzero = mu[mu != 0, None]
    err = 0.0
    for t, count in enumerate(counts, 1):
        g = softmax(logits) - count / 128
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        mhat, root = m / (1 - 0.9**t), np.sqrt(v / (1 - 0.999**t))
        lr = 1e-4 * min((t - 1) / 200, 1.0)
        factor = 1 / (root + 1e-8) + (nonzero**2 / (np.abs(nonzero) * root + 1e-8)).sum(0)
        if validate and t <= 64:
            gw = np.outer(mu, softmax(mu @ weights + bias) - count / 128)
            mw, vw = 0.9 * mw + 0.1 * gw, 0.999 * vw + 0.001 * gw * gw
            weights = weights * (1 - lr * 1e-4) - lr * (mw / (1 - 0.9**t)) / (
                np.sqrt(vw / (1 - 0.999**t)) + 1e-8
            )
            bias = bias * (1 - lr * 1e-4) - lr * mhat / (root + 1e-8)
        logits = logits * (1 - lr * 1e-4) - lr * mhat * factor
        if validate and t <= 64:
            err = max(err, float(abs(mu @ weights + bias - logits).max()))
    assert err < 1e-10
    return dict(
        argmax=int(logits.argmax()),
        plus50_rank=int(1 + (logits > logits[23]).sum()),
        max64_error=err if validate else None,
    )


def main():
    assert jax.default_backend() == "cpu"
    model, _, _ = R.load_trained_model(CHECKPOINT)
    f = np.load(HERE / "features.npz")
    w = np.load(HERE / "folded-heads.npz")
    native = {}
    for mode in ("raw", "centered", "scaled", "scaled_shuffled_labels"):
        kernel, bias = w[mode + "_kernel"], w[mode + "_bias"]
        model.dense_azimuth.kernel.value = jnp.asarray(kernel)
        model.dense_azimuth.bias.value = jnp.asarray(bias)
        native[mode] = {}
        for cohort in ("circle", "arbitrary"):
            h = f[cohort + "__correct__h"]
            logits = np.concatenate(
                [np.asarray(model.dense_azimuth(jnp.asarray(batch))) for batch in np.split(h, 64)]
            )
            reference = h @ kernel + bias
            native[mode][cohort] = dict(
                **scores(logits, f["test_labels"][:, 0], f["test_truth"]),
                numpy_winner_diff=int((logits.argmax(1) != reference.argmax(1)).sum()),
                max_logit_error=float(abs(logits - reference).max()),
            )
    _, _, params, _, _ = R.build(R.SMALL, seed=0)
    tree = {
        jax.tree_util.keystr(p): np.asarray(v, dtype="f8")
        for p, v in jax.tree_util.tree_flatten_with_path(params)[0]
    }
    W, b = (tree["['dense_azimuth']['" + k + "'].value"] for k in ("kernel", "bias"))
    mu = f["train__h"].astype("f8").mean(0)
    c = np.load(HERE / "train-histograms.npz")["azimuth_by_batch"]
    R.write_json(
        HERE / "verification.json",
        dict(native=native, chronological=replay(c, mu, W, b, True), reverse=replay(c[::-1], mu, W, b)),
    )


if __name__ == "__main__":
    main()
