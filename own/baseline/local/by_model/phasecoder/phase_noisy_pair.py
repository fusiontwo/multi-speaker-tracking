"""Score clean and noisy Small weights on the same held-out clean, mixed, noise and silent windows."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import R, RUN, digest
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import softmax


def run(out, paired=False, checkpoints=None):
    hp, g, initial, rest, u = ctx = public()
    fn = functions(ctx, "reference")[0]
    feat = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    render = R.make_fns(g, rest, hp, u)["wave"]
    paths = {
        "clean": RUN / "native-rooms/weights-13312.npz",
        "noisy": RUN / "native-noisy/weights-3072.npz",
    }
    if paired:
        paths = {
            "clean": RUN / "paired-rotation/weights-21504.npz",
            "noisy": RUN / "paired-noisy/weights-3072.npz",
        }
    if checkpoints is not None:
        paths = dict(zip(("clean", "noisy"), checkpoints, strict=True))
    states = {k: R.tree_load(p, initial) for k, p in paths.items()}
    win = R.Window()
    win.keys = [0]
    win.shards = {0: R.load_shard(R.VALBANK)}
    win.counts = [len(win.shards[0]["room"])]
    speech = R.load_pool(R.val_pool_files(160))
    esc = R.load_esc({5})
    rows = []
    for i in range(24):
        c = 3 + i % 6
        b = R.assemble(
            np.random.default_rng([859130, i]),
            c,
            16,
            win,
            speech,
            esc,
            label_rir_support=True,
            source_metadata=True,
        )
        y, t = R.source_targets(b["source_xyz"])
        m = b["mpe"]
        for tag, s, d in (
            ("clean", 1, 0),
            ("mixed", 1, 1),
            ("noise", 0, 1),
            ("silence", 0, 0),
        ):
            batch = {k: b[k] for k in ("spc", "rir", "dsp", "drir", "snr")}
            batch.update(keep_s=np.full(16, s, "f4"), keep_d=np.full(16, d, "f4"))
            w = np.asarray(render(batch))
            if tag == "clean":
                clean = w
            levels = np.sqrt((w * w).mean((1, 2)))
            if tag == "mixed":
                noise_rms = np.sqrt(np.mean((w - clean) ** 2, axis=(1, 2)))
                speech_rms = np.sqrt(np.mean(clean**2, axis=(1, 2)))
                ok = (noise_rms > 1e-8) & (speech_rms > 1e-8)
                np.testing.assert_allclose(
                    20 * np.log10(speech_rms[ok] / noise_rms[ok]),
                    b["snr"][ok],
                    atol=0.01,
                )
            xx = feat(w)
            for name, state in states.items():
                a, e, dist = map(np.asarray, fn(state, xx, m, jnp.zeros((16, 1))))
                p = softmax(a, axis=1)
                q = softmax(a[:, :37], axis=1)
                emit = a.argmax(1) != 37
                err = abs((a[:, :37].argmax(1) * 10 - 180 - t[:, 0] + 180) % 360 - 180)
                for j in range(16):
                    rows.append(
                        (
                            name,
                            tag,
                            bool(s and np.any(clean[j])),
                            bool(emit[j]),
                            float(levels[j]),
                            float(b["snr"][j]),
                            float(p[j, -1]),
                            float(-np.sum(q[j] * np.log(q[j].clip(1e-30)))),
                            float(err[j]),
                            int(e[j].argmax() == y[j, 1]),
                            int(dist[j].argmax() == y[j, 2]),
                        )
                    )
    result = {}
    for name in states:
        result[name] = {}
        for tag in ("clean", "mixed", "noise", "silence"):
            v = np.array([r[2:] for r in rows if r[:2] == (name, tag)])
            active, emit = v[:, 0].astype(bool), v[:, 1].astype(bool)
            hit = v[:, 6] <= 10

            def mean(a):
                return float(np.mean(a)) if len(a) else None

            result[name][tag] = dict(
                n=len(v),
                active=int(active.sum()),
                rms_quantiles=np.quantile(v[:, 2], [0.05, 0.5, 0.95]).tolist(),
                nominal_snr_range=[v[:, 3].min(), v[:, 3].max()]
                if tag == "mixed"
                else None,
                no_source_p=mean(v[:, 4]),
                direction_entropy=mean(v[:, 5]),
                coverage=mean(emit[active]),
                fpr=mean(emit[~active]),
                forced_direction_acc=mean(hit[active]),
                conditional_acc=mean(hit[active & emit]),
                all_active_acc=mean((hit & emit)[active]),
                elevation_class_acc=mean(v[active, 7]),
                distance_class_acc=mean(v[active, 8]),
            )
    out.write_text(
        json.dumps(
            dict(
                checkpoints={k: digest(p) for k, p in paths.items()},
                scope="paired held-out synthetic windows; presence verified from rendered speech",
                measurements=result,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--paired", action="store_true")
    source.add_argument("--checkpoints", nargs=2, type=Path, metavar=("CLEAN", "NOISY"))
    args = p.parse_args()
    run(args.output, args.paired, args.checkpoints)
