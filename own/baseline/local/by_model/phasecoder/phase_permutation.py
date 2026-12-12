"""Apply physically equivalent rewiring and array rotations to the same test waveforms."""

import sys
from pathlib import Path
from flax import nnx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R


def run():
    ctx = R.build(R.SMALL)
    hp, g, p, r, u = ctx
    data, _ = P.collect(ctx, 128)
    cu, mh, _, _ = R.import_official()
    big = mh.HParams()
    tg, t, tr = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=big), nnx.Param, ...)
    small = P.record_function(g, r, hp, u)
    models = {
        "release6m": (P.record_function(tg, tr, big, u), t),
        "yaw98656": (small, P.load_params(P.PARENT, p)),
        "final107727": (small, P.load_params(P.FINAL, p)),
    }
    receipt = {}
    for k, (fn, w) in models.items():
        receipt[k] = {}
        for group in ("known_yaw", "new_room4"):
            wave, xyz, _, truth = data[group]
            order = np.argsort(np.random.default_rng(37822).random((len(wave), 4)), axis=1)
            swapped = np.take_along_axis(wave, order[:, None, :], axis=2)
            reordered = np.take_along_axis(xyz, order[:, :, None], axis=1)
            back = np.argsort(order, axis=1)
            np.testing.assert_array_equal(np.take_along_axis(swapped, back[:, None, :], axis=2), wave)
            np.testing.assert_array_equal(np.take_along_axis(reordered, back[:, :, None], axis=1), xyz)
            rot = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            out = {}
            for tag, x, c, target in [
                ("unchanged", wave, xyz, truth),
                ("rewired", swapped, reordered, truth),
                ("only_wave_reordered", swapped, xyz, truth),
                ("frame_rotated", wave, xyz @ rot, truth + 90),
            ]:
                logits = P.get_logits(fn, w, x, c)
                summary = P.score(logits, target)
                if tag == "unchanged":
                    orig = logits
                summary["mean_abs_logit_shift"] = float(np.mean(abs(logits - orig)))
                summary["same_forced_class_on_speech"] = int(
                    ((logits[:, :37].argmax(1) == orig[:, :37].argmax(1)) & np.isfinite(target)).sum()
                )
                out[tag] = summary
            receipt[k][group] = out
    P.dump("permutation.json", receipt)


if __name__ == "__main__":
    run()
