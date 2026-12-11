"""Factor physical channel binding and sequential position encoding under identical rewiring."""

import sys
from pathlib import Path
import jax
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_reference import public, save, R


def run():
    ctx = public()
    hp, g, p, r, u = ctx
    scene, _ = P.collect(ctx, 128)
    cu, hm, _, _ = R.import_official()
    bh = hm.HParams()
    bg, bp, br = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=bh), nnx.Param, ...)
    result = {}
    for model, gg, ww, rr in [
        ("scratch", g, p, r),
        ("yaw", g, P.load_params(P.PARENT, p), r),
        ("release6m", bg, bp, br),
    ]:
        for layout in ("repeat", "tile"):
            for seq in (True, False):

                @jax.jit
                def calc(w, geo):
                    return R.forward_logits(
                        nnx.merge(gg, ww, rr),
                        u.get_mag_phase_features(w, hparams=hp),
                        geo,
                        layout=layout,
                        sequential=seq,
                    )[0]

                for key in ("known_yaw", "new_room4"):
                    w, xyz, _, t = scene[key]
                    order = np.argsort(np.random.default_rng(912).random(xyz.shape[:2]), axis=1)

                    def pred(w, xyz):
                        m = R.mpe_batch(xyz).astype("f4")
                        return np.concatenate(
                            [
                                np.asarray(calc(w[i : i + 32], m[i : i + 32]))
                                for i in range(0, len(w), 32)
                            ]
                        )

                    a = pred(w, xyz)
                    b = pred(
                        np.take_along_axis(w, order[:, None, :], axis=2),
                        np.take_along_axis(xyz, order[:, :, None], axis=1),
                    )
                    result["/".join([model, layout, str(seq), key])] = dict(
                        before=P.score(a, t)["direction_acc10"],
                        after=P.score(b, t)["direction_acc10"],
                        max_logit_delta=float(abs(a - b).max()),
                        argmax_agreement=float((a.argmax(1) == b.argmax(1)).mean()),
                    )
    save("binding-ablation.json", result)


if __name__ == "__main__":
    run()
