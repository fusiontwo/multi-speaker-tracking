"""Compare the archived diagnostic labels and the targets actually used in training."""
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trace as original


def main():
    assert jax.default_backend() == "cpu"
    release = original.R
    source = original.src
    checkpoint = source.PARENT / "final-params.npz"
    receipt = source.read(HERE / "trace.json")
    assert release.tb.sha256(checkpoint) == receipt["checkpoint_sha"]
    with np.load(HERE / "tensors.npz", allow_pickle=False) as data:
        features = np.concatenate([data["initial_magnitude"], data["initial_phase"]], axis=3)
        geometry = data["geometry"]
        truth = data["truth"]
        old_logits = data["endpoint_logits"]
        hidden = data["endpoint_representation"]
    model, _, _ = release.load_trained_model(checkpoint)
    graph, params, state = nnx.split(model, nnx.Param, ...)
    old_azimuth = np.rint((truth + 180) / 10).astype(int)
    azimuth, elevation, distance = release.grids()
    targets = np.stack([abs(azimuth[None] - truth[:, None]).argmin(1),
                        np.full(len(truth), abs(elevation).argmin()),
                        np.full(len(truth), abs(distance - 2).argmin())], axis=1).astype("i4")
    expected = np.array([min(range(len(azimuth)), key=lambda i: (abs(a-azimuth[i]), i))
                         for a in truth])
    np.testing.assert_array_equal(targets[:, 0], expected)
    np.testing.assert_array_equal(targets[truth % 10 == 0, 0], old_azimuth[truth % 10 == 0])
    assert np.any(targets[:, 0] != old_azimuth)
    old = targets.copy()
    old[:, 0] = old_azimuth

    def loss(p, labels):
        a, d, e, _ = release.forward_logits(nnx.merge(graph, p, state), features, geometry)
        losses = [-jax.nn.log_softmax(v)[jnp.arange(len(truth)), labels[:, i]].mean()
                  for i, v in enumerate((a, e, d))]
        return losses[0] + losses[1] + .5 * losses[2], a

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    result = {}
    for name, labels in (("archived", old), ("trainer", targets)):
        (value, logits), gradients = evaluate(params, labels)
        np.testing.assert_allclose(np.array(logits), old_logits, atol=3e-5, rtol=0)
        norms = original.layer_norms(gradients)
        if name == "archived":
            assert norms.keys() == receipt["diagnostic_gradient"].keys()
            for key, norm in norms.items():
                np.testing.assert_allclose(norm, receipt["diagnostic_gradient"][key], atol=2e-5, rtol=5e-4)
        shifted = old_logits.astype("f8") - old_logits.max(1, keepdims=True)
        p = np.exp(shifted)
        residual = p / p.sum(1, keepdims=True)
        residual[np.arange(len(truth)), labels[:, 0]] -= 1
        head = gradients["dense_azimuth"]
        expected_bias = residual.mean(0)
        expected_kernel = hidden.astype("f8").T @ residual / len(truth)
        np.testing.assert_allclose(head["bias"].value, expected_bias, atol=5e-7, rtol=1e-4)
        np.testing.assert_allclose(head["kernel"].value, expected_kernel, atol=5e-7, rtol=1e-4)
        result[name] = dict(loss=float(value), labels=labels.tolist(), per_parameter_gradient_norm=norms,
                            class23_target_count=int((labels[:, 0] == 23).sum()),
                            class23_bias_gradient=float(expected_bias[23]))
    with (HERE / "tensors.npz").open("rb") as src:
        binding = hashlib.file_digest(src, "sha256").hexdigest()
    result.update(checkpoint_sha256=receipt["checkpoint_sha"], tensor_sha256=binding,
                  n=len(truth), label_differences=int(np.sum(targets[:, 0] != old_azimuth)),
                  bearings_with_differences=np.unique(truth[targets[:, 0] != old_azimuth]).tolist())
    pending = HERE / "gradient-targets.tmp"
    pending.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    pending.replace(HERE / "gradient-targets.json")


if __name__ == "__main__":
    main()
