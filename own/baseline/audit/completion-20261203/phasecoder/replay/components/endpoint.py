"""Apply the preregistered substitutions on the 32 matched physical inputs."""
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1]
sys.path[:0] = [str(HERE), str(PANEL.parents[2]/"recipes")]
from intervention import compare
import phasecoder_1p5m_retrain_20261202 as release


def main():
    assert jax.default_backend() == "cpu"
    endpoint = PANEL.parents[1]/"phasecoder-continuous-rotation/final-params.npz"
    source = json.loads((PANEL/"trace.json").read_bytes())
    assert release.tb.sha256(endpoint) == source["checkpoint_sha"]
    hp, gd, initial, rest, _ = release.build(release.SMALL, seed=0)
    final = release.tree_load(endpoint, initial)
    with np.load(PANEL/"tensors.npz", allow_pickle=False) as data:
        features = jnp.asarray(np.concatenate([data["initial_magnitude"],data["initial_phase"]],axis=3))
        geometry = jnp.asarray(data["geometry"])
        truth = data["truth"]
        reference = {k:data[k+"_logits"] for k in ("initial","endpoint")}
    @jax.jit
    def forward(p, acoustic, microphone):
        return release.forward_logits(nnx.merge(gd,p,rest),acoustic,microphone)[0]
    def logits(p):
        return np.asarray(forward(p,features,geometry))
    def classes(z):
        return np.stack((z[:,:release.NO_AZ].argmax(1),z.argmax(1)),axis=1)
    for label,p in (("initial",initial),("endpoint",final)):
        z=logits(p)
        np.testing.assert_allclose(z,reference[label],atol=3e-5,rtol=0)
        np.testing.assert_array_equal(classes(z),classes(reference[label]))
    record, vectors = compare(initial,final,lambda p:classes(logits(p)),classes(reference["initial"]),
                              classes(reference["endpoint"]),23)
    grid = release.grids()[0]
    record["within_10_degrees"] = {}
    for name, v in vectors.items():
        diff = np.abs((grid[v[:,0]] - truth + 180) % 360 - 180)
        record["within_10_degrees"][name] = int(((diff <= 10) & (v[:,1] != release.NO_AZ)).sum())
    np.savez(HERE/"endpoint-classes.npz",**vectors)
    record.update(checkpoint_sha256=source["checkpoint_sha"],panel_sha256=release.tb.sha256(PANEL/"tensors.npz"),
                  indices_sha256=release.tb.sha256(HERE/"endpoint-classes.npz"))
    release.write_json(HERE/"endpoint.json",record)

if __name__ == "__main__":
    main()
