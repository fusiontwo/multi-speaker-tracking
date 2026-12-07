"""Quantify downstream direction errors caused by translating a physically unchanged array."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from flax import nnx

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from phase_freefield_origin import previous_scene, renderer
from phase_graft import forward, p


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def score(logits, truth):
    direction = logits[:, :p.R.NO_AZ].argmax(axis=1)
    predicted = logits.argmax(axis=1)
    pair = np.column_stack((direction, predicted))
    return p.G._gate3d_azimuth_metrics(pair, truth, p.R.grids()[0])


def panels():
    files = p.R.val_pool_files(96)
    voices = p.R.load_pool(files, threads=1)
    native_render = renderer()
    old = previous_scene()
    for name, count in (("rotated_square", 4), ("arbitrary", 7)):
        generator = np.random.default_rng(81313)
        mics = (p.G._gate3d_microphones(None, 32, count, geometry_rng=generator, continuous=True)
                if count == 4 else p.G._gate3d_microphones(generator, 32, count))
        # Local and room descriptions of precisely the same array, direction and dry speech.
        translated = mics + np.array([3.0, 2.0, 1.0])
        def physical(fn, coords):
            dry, distances, embedding, _, angles = fn(np.random.default_rng(93173), coords, voices, p.R.grids())
            wave = np.concatenate([np.asarray(native_render(dry[i:i+4], distances[i:i+4]))
                                   for i in range(0, len(dry), 4)])
            return wave, embedding, angles
        centred = physical(old, mics)
        before = physical(old, translated)
        after = physical(p.G._gate3d_source_scene, translated)
        assert all(np.array_equal(x, y) for x, y in zip(centred, after))
        np.testing.assert_array_equal(before[2], after[2])
        yield name, (centred, before, after)


def main():
    scope, template = p.native.setup()
    small = forward(scope["gd"], scope["rest"], scope["hp"], scope["ut"])
    cu, mh, _, ut = p.R.import_official()
    hp = mh.HParams()
    gd, params, rest = nnx.split(cu.load_model(checkpoint_path=p.R.tb.CKPT, hparams=hp), nnx.Param, ...)
    models = [("public_6m", forward(gd, rest, hp, ut), params)]
    for label, path in (("healthy_98656", p.PARENT), ("collapsed_122656", p.PREV/"phase-transfer/arbitrary_array-endpoint.npz")):
        models.append((label, small, p.R.tree_load(path, template)[0]))
    results = {}
    for key, inputs in panels():
        entry = {"waveform_sha256": [digest(panel[0]) for panel in inputs]}
        for label, fn, weights in models:
            output = []
            for wave, embedding, truth in inputs:
                output.append(np.concatenate([np.asarray(fn(weights, wave[i:i+4], embedding[i:i+4])[0])
                                              for i in range(0, len(wave), 4)]))
            np.testing.assert_array_equal(output[0], output[2])
            entry[label] = {"centred": score(output[0], truth), "old_translated": score(output[1], truth),
                            "corrected_translated": score(output[2], truth),
                            "logits_sha256": [digest(v) for v in output]}
        results[key] = entry
    path = here/"phase-origin-predictions.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    main()
