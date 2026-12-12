"""Quantify held-room direction learning along one B512 trajectory."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import R, digest


def run(prior, fresh, folder, out, canonical=False):
    bank = R.load_shard(R.VALBANK)
    scores = {}
    clusters = []
    if canonical:
        inputs = [(prior, ["step50000"]), (fresh, ["step60000", "step75000"])]
        parents = ("step50000", "step60000")
        end_step = 75000
    else:
        inputs = [
            (prior, ["scratch2560"]),
            (fresh, ["step5000", "step10000", "step25000", "step50000"]),
        ]
        parents = ("scratch2560", "step10000", "step25000")
        end_step = 50000
    for path, tags in inputs:
        with np.load(path) as z:
            for tag in tags:
                groups = []
                hits = []
                ce = []
                ent = []
                for c in (4, 6, 8):
                    key = f"held_{c}ch_clean"
                    ix = np.random.default_rng([491430, c, 0]).integers(
                        len(bank["room"]), size=64
                    )
                    label = z[key + "_labels"][:, 0]
                    active = label != 37
                    truth = z[key + "_reference"][active, 0]
                    logits = z[tag + "_" + key + "_logits"][active, :37].astype(float)
                    logp = logits - logsumexp(logits, axis=1, keepdims=True)
                    ce.extend(-logp[np.arange(len(logp)), label[active]])
                    ent.extend(-(np.exp(logp) * logp).sum(1))
                    az = logits.argmax(1) * 10 - 180
                    hits.extend(abs((az - truth + 180) % 360 - 180) <= 10)
                    groups.extend(bank["room"][ix][active])
                if clusters:
                    np.testing.assert_array_equal(groups, clusters)
                else:
                    clusters = groups
                scores[tag] = dict(
                    hits=np.array(hits, dtype=int),
                    nll=np.array(ce),
                    entropy=np.array(ent),
                )
    ids = np.unique(clusters)
    group = np.array(clusters)
    rng = np.random.default_rng(73743)
    samples = rng.integers(len(ids), size=(10000, len(ids)))
    n = np.array([(group == i).sum() for i in ids])
    comparisons = {}
    for parent in parents:
        delta = scores[f"step{end_step}"]["hits"] - scores[parent]["hits"]
        sums = np.array([delta[group == i].sum() for i in ids])
        boot = sums[samples].sum(1) / n[samples].sum(1)
        comparisons[parent] = dict(
            delta_hits=int(delta.sum()),
            direction_acc_diff_95pct_cluster_percentiles=np.quantile(
                boot, [0.025, 0.975]
            ).tolist(),
        )
    chunks = {}
    for f in folder.glob("step-*.json"):
        r = json.loads(f.read_text())
        ps = [v for k, v in r["panels"].items() if k.endswith("ch_clean")]
        if not ps:
            continue
        end = ((r["step"] - 1) // 5000 + 1) * 5000
        chunks.setdefault(end, []).append(
            [
                r["loss"],
                sum(v["total_loss"] * (v["active"] + v["negative"]) for v in ps) / 192,
                sum(v["hits"] for v in ps),
                sum(v["head_ce"][0] * v["active"] for v in ps) / 188,
            ]
        )
    data = dict(
        room_bank_sha256=digest(R.VALBANK),
        active_windows=len(clusters),
        unique_rooms=len(ids),
        uniform_active_direction_nll=float(np.log(37)),
        milestones={
            k: dict(
                direction_hits=int(v["hits"].sum()),
                active_direction_nll=float(v["nll"].mean()),
                active_posterior_entropy=float(v["entropy"].mean()),
            )
            for k, v in scores.items()
        },
        rolling_groups={
            k: dict(
                records=len(v),
                mean_train_loss=float(np.mean(v, 0)[0]),
                mean_held_loss=float(np.mean(v, 0)[1]),
                mean_room_hits=float(np.mean(v, 0)[2]),
                mean_azimuth_ce=float(np.mean(v, 0)[3]),
            )
            for k, v in sorted(chunks.items())
        },
    )
    data[f"paired_change_to_{end_step}"] = comparisons
    out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "fresh", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--canonical", action="store_true")
    run(**vars(p.parse_args()))
