"""Check the counterfactual's cost on held-out ESC-50 background and unseen speech."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R


def run():
    ctx = R.build(R.SMALL)
    hp, g, init, rest, u = ctx
    f = R.make_fns(g, rest, hp, u)
    record = P.record_function(g, rest, hp, u)
    _, win = P.windows()
    pool = R.load_pool(R.val_pool_files(320))
    esc = R.load_esc({5})
    folder = P.BASE / "local/by_model/phasecoder/training_runs/recovery-20261211"
    paths = {
        "clean_parent": folder / "adam-107360.npz",
        "original": folder / "original-noisy-endpoint.npz",
        "zero_distractor_when_no_target": folder / "zero_distractor_when_no_target-noisy-endpoint.npz",
    }
    params = {k: P.load_params(path, init) for k, path in paths.items()}
    truth = []
    nonzero = []
    rows = {k: [] for k in params}
    for i in range(32):
        b = R.assemble(
            np.random.default_rng([24987, i]),
            4 if i % 2 else 7,
            64,
            win,
            pool,
            esc,
            label_rir_support=True,
        )
        w = np.asarray(f["wave"](R.to_device(b)))
        truth.append(b["truth"][:, 0])
        nonzero.append(np.any(w != 0, axis=(1, 2)))
        for k, p in params.items():
            rows[k].append(P.get_logits(record, p, w, b["mics"]))
    t = np.concatenate(truth)
    nz = np.concatenate(nonzero)
    result = {}
    for k, chunks in rows.items():
        logits = np.concatenate(chunks)
        emit = logits.argmax(1) != 37
        result[k] = P.score(logits, t)
        for name, subset in [("exact_zero", ~nz), ("distractor_only", nz & ~np.isfinite(t))]:
            result[k][name] = dict(n=int(subset.sum()), false_positives=int(emit[subset].sum()))
    P.dump(
        "noisy-holdout.json",
        dict(
            seed=24987, esc_folds=[5], models=result, checkpoints={k: P.sha(p) for k, p in paths.items()}
        ),
    )


if __name__ == "__main__":
    run()
