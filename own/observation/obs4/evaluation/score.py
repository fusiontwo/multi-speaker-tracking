"""Independent recording-level evaluation, 10ms grid. No prediction-time imports of this module."""

import json, csv, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from data.scenes import RAW, manifest
from models.nemo_score import reference
from training.features import annotation

OUT = Path("results/aggregated")


def identity(y, h):
    inter = y.astype("f").T @ h.astype("f")
    a, b = linear_sum_assignment(-inter)
    return a, b, inter


def mapped(y, h, ab):
    out = np.zeros_like(y)
    a, b = ab[:2]
    out[:, a] = h[:, b]
    return out


def weakframe(dataset, index, mask, y):
    weak = np.zeros_like(y)
    gap = np.zeros(len(y))
    sep = np.zeros(len(y))
    if dataset == "N01":
        z = np.load(RAW / "N01_spatial.npz")
        t = z["pos"][:, None] // 160 + np.arange(24) - np.flatnonzero(mask)[0]
        weak[t, z["w"][:, None]] = True
        gap[t] = z["gap"][:, None]
        sep[t] = np.abs((z["deg"][z["d"]] - z["deg"][z["w"]] + 180) % 360 - 180)[
            :, None
        ]
    elif dataset == "confirm":
        power, az = index
        over = y.all(1)
        e = (power * over[:, None]).reshape(-1, 24, 2).sum(1)
        g = 10 * np.log10((e.max(1) + 1e-14) / (e.min(1) + 1e-14))
        gap = np.repeat(g, 24)
        weak[np.arange(len(y)), np.repeat(e.argmin(1), 24)] = over
        sep[:] = abs((az[0] - az[1] + 180) % 360 - 180)
    assert not (weak & ~y).any()
    return weak, gap, sep


def blocks(a):
    return np.where(np.diff(np.r_[False, a, False]))[0].reshape(-1, 2)


def load_data(name):
    with np.load(RAW / f"evidence_{name}.npz") as data:
        out = {
            k[11:]: np.unpackbits(data[k], axis=2).astype(bool)
            for k in data.files
            if k.startswith("prediction_")
        }
        diag = {
            k: data[k]
            for k in [
                "p",
                "m5_13_a",
                "utility",
                "rates",
                "miss",
                "slot",
                "selected_q",
                "scout",
                "scores_full",
                "scores_acoustic",
                "scores_attention",
                "scores_efficient",
            ]
        }
    if (RAW / f"contrast_{name}.npz").exists():
        with np.load(RAW / f"contrast_{name}.npz") as d:
            for k in d.files:
                if k.startswith("contrast_"):
                    out[k] = np.unpackbits(d[k], axis=2).astype(bool)
    robust_file = RAW / f"robust_{name}.npz"
    if robust_file.exists():
        with np.load(robust_file) as d:
            for k in d.files:
                if k.startswith("prediction_"):
                    out[k[11:]] = np.unpackbits(d[k], axis=2).astype(bool)
    loss_file = RAW / f"loss_{name}.npz"
    if loss_file.exists():
        with np.load(loss_file) as d:
            extra = np.unpackbits(d["no_damage_loss"], axis=2).astype(bool)
            if "no_damage_loss" in out:
                assert np.array_equal(out["no_damage_loss"], extra)
            out["no_damage_loss"] = extra
    return out, diag


def scenes(dataset):
    if dataset in ["N01", "N11"]:
        if dataset == "N01":
            mask, y, _ = reference(272701, False)
        else:
            with np.load(RAW / "nemo_N11_ref.npz") as r:
                mask, y = r["mask"].astype(bool), r["y"].astype(bool)
        out, d = load_data(dataset)
        yield dataset, y, mask, out, d, None
    elif dataset == "aishell_full":
        for r in manifest("real", "test"):
            name = r["id"]
            out, d = load_data(name)
            y = annotation(r)[0]
            assert 0 <= len(d["p"]) * 24 - len(y) < 24
            yield name, y, np.ones(len(y), bool), out, d, None
    elif dataset == "ali":
        for r in json.load(open("data/manifests/ali.json")):
            name = r["id"]
            out, d = load_data(name)
            start = r["start"] // 160
            y = annotation(r)[0][start : start + r["blocks"] * 24]
            assert len(y) == len(d["p"]) * 24
            yield name, y, np.ones(len(y), bool), out, d, None
    elif dataset in ("prefix", "middle"):
        for r in manifest("real", "test"):
            name = dataset + "_" + r["id"]
            out, d = load_data(name)
            full = annotation(r)[0]
            start = (
                0
                if dataset == "prefix"
                else next(
                    z["start"] // 160
                    for z in json.load(open("data/manifests/middle.json"))
                    if z["id"] == name
                )
            )
            y = full[start : start + len(d["p"]) * 24]
            yield name, y, np.ones(len(y), bool), out, d, None
    else:
        for i in range(
            4 if dataset == "stress" else len(manifest("synth", dataset)) // 16
        ):
            name = f"{dataset}_{i:04}"
            out, d = load_data(name)
            with np.load(RAW / f"audio_{name}.npz") as a:
                for j, (y, pw, az) in enumerate(zip(a["y"], a["power"], a["az"])):
                    sl = slice(24 * j, 24 * j + 24)
                    yield (
                        name + f"_{j}",
                        y,
                        np.ones(len(y), bool),
                        {k: v[sl] for k, v in out.items()},
                        {k: v[sl] for k, v in d.items()},
                        (pw, az),
                    )


def ordered(h, mask):
    return h.reshape(-1, 8)[: len(mask)][mask]


def oracle(y, mask, base, ab, pred):
    # ORACLE: maximize same-state group net on scored frames, one action per 240ms
    pay = []
    valid = np.flatnonzero(mask)
    n = len(pred["nemotron"])
    for j in range(4):
        h = ordered(pred["fixed_action" + str(j)], mask)
        add = h & ~base
        a = mapped(y, add, ab)
        tp = (a & y).sum(1)
        fp = add.sum(1) - tp
        exact = ((mapped(y, base, ab) == y).all(1)) & (base.sum(1) == y.sum(1))
        extra = np.maximum(0, h.sum(1) - y.sum(1)) - np.maximum(
            0, base.sum(1) - y.sum(1)
        )
        pay.append(
            np.bincount(
                valid // 24,
                weights=tp - extra - 0.25 * exact * fp - 0.12 * fp,
                minlength=n,
            )
            / 24
        )
    pay = np.stack(pay, 1)
    best = pay.argmax(1)
    hyp = np.stack([pred["fixed_action" + str(i)] for i in range(4)], 1)[
        np.arange(n), best
    ]
    pred["oracle_forced"] = hyp
    pred["oracle_gate"] = np.where(pay.max(1)[:, None, None] > 0, hyp, pred["nemotron"])
    return pay


def score(dataset):
    data = []
    buckets = defaultdict(lambda: np.zeros(4, "i8"))
    audit = []
    spks = []
    trigger = []
    cal = []
    for recording, y, mask, pred, diag, index in scenes(dataset):
        base = ordered(pred["nemotron"], mask)
        ab = identity(y, base)
        old = mapped(y, base, ab)
        weak, gap, sep = weakframe(dataset, index, mask, y)
        r = y.sum(1)
        ov = r >= 2
        one = base.sum(1) == 1
        true = old & y
        exact = (true.sum(1) == r) & (base.sum(1) == r)
        both = r == 2
        # Previously observed on model side, defined relative to baseline slot outputs at earlier times.
        seen = np.vstack(
            [np.zeros((1, y.shape[1]), bool), np.maximum.accumulate(old, axis=0)[:-1]]
        )
        active = y.sum(0) > 0
        ref = y.sum()
        oc = (ov & one)[:, None] & (y & ~old)
        runs = [(j, a, b) for j in range(y.shape[1]) for a, b in blocks(y[:, j])]
        pay = oracle(y, mask, base, ab, pred)
        u = diag["utility"]
        a = diag["m5_13_a"]
        good = np.bincount(np.flatnonzero(mask) // 24, minlength=len(a)) == 24
        predsel = pay[np.arange(len(a)), u.argmax(1)]
        audit.append(
            dict(
                id=recording,
                n=int(good.sum()),
                chosen=int(((a >= 0) & good).sum()),
                disagree=int(((np.ptp(pay, axis=1) > 1e-7) & good).sum()),
                selected=float(predsel[good].sum()),
                fixed=float(pay[good, 2].sum()),
                oracle=float(pay[good].max(1).sum()),
                expected=float(u[good].max(1).sum()),
                error=float(np.abs(u - pay)[good].sum() / 4),
                pair_wins=int(((predsel > pay[:, 2]) & good).sum()),
                pair_losses=int(((predsel < pay[:, 2]) & good).sum()),
            )
        )
        obs = np.column_stack(
            [
                np.bincount(np.flatnonzero(mask) // 24, weights=col, minlength=len(a))
                / 24
                for col in [(y & ~old).any(1)]
            ]
        )[:, 0]
        for j in range(4):
            h = ordered(pred["fixed_action" + str(j)], mask)
            add = h & ~base
            tp = (mapped(y, add, ab) & y).any(1)
            fp = add.any(1) & ~tp
            for label, actual, estimate in [
                ("rec", tp, diag["rates"][:, j, 0]),
                ("damage", fp & exact, diag["rates"][:, j, 1]),
                ("false", fp, diag["rates"][:, j, 2]),
            ]:
                val = (
                    np.bincount(
                        np.flatnonzero(mask) // 24, weights=actual, minlength=len(a)
                    )
                    / 24
                )
                cal.append((label, np.stack([val, estimate], 1)[good]))
        cal.append(("miss", np.stack([obs, diag["miss"]], 1)[good]))
        for key, v in pred.items():
            h = ordered(v, mask)
            align = identity(y, h)
            est = mapped(y, h, align)
            hit = (est & y).sum(1)
            k = h.sum(1)
            miss = (r - k).clip(min=0)
            fa = (k - r).clip(min=0)
            conf = np.minimum(r, k) - hit
            der = miss + fa + conf
            assert (conf >= 0).all()
            iou = align[2] / np.maximum(
                1, y.sum(0)[:, None] + h.sum(0)[None, :] - align[2]
            )
            aligned = mapped(y, h, ab)
            recovered = ~old & aligned & y
            loss = true & ~aligned
            added = (h & ~base).sum() - recovered.sum()
            spoiled = exact & ((h != base).any(1))
            recall = (est & y).sum(0) / np.maximum(1, y.sum(0))
            er = (aligned & ~y).sum(1)
            # With a defined weak-source block, a weak proposal is any emitted slot except the matched strong one.
            wk = weak.any(1)
            wp = k[wk].sum() - ((y & ~weak & aligned)[wk]).sum()
            row = dict(
                dataset=dataset,
                recording=recording,
                model=key,
                frames=len(y),
                ref=ref,
                pred=k.sum(),
                hit=hit.sum(),
                err=der.sum(),
                miss=miss.sum(),
                fa=fa.sum(),
                conf=conf.sum(),
                count_err=np.abs(r - k).sum(),
                ov_frames=ov.sum(),
                ov_ref=r[ov].sum(),
                ov_err=der[ov].sum(),
                ov_correct=hit[ov].sum(),
                overlap_events=len(blocks(ov)),
                dual=both.sum(),
                both=(hit[both] == 2).sum(),
                single_err=der[~ov].sum(),
                single_ref=r[~ov].sum(),
                eligible=oc.sum(),
                second=(oc & recovered).sum(),
                base_hit=true.sum(),
                missed=ref - true.sum(),
                recover=recovered.sum(),
                damage=loss.sum(),
                fp=added,
                net=int(recovered.sum() - loss.sum() - added),
                exact=exact.sum(),
                spoiled=spoiled.sum(),
                utterances=len(runs),
                weak=weak.sum(),
                weak_hit=(weak & aligned).sum(),
                weak_pred=wp,
                weak6=(weak & (gap >= 6)[:, None]).sum(),
                weak6hit=(weak & aligned & (gap >= 6)[:, None]).sum(),
                weakevents=len(blocks(wk)),
                lowtime=y[:, y.sum(0) < 1000].sum(),
                lowhit=(aligned & y)[:, y.sum(0) < 1000].sum(),
                seen=(seen & y & ~old).sum(),
                seenrec=(seen & recovered).sum(),
                new=(~seen & y & ~old).sum(),
                newrec=(~seen & recovered).sum(),
                spk=active.sum(),
                lost=((recall == 0) & active).sum(),
                macro=recall.sum(),
                worst=recall[active].min() if active.any() else 0,
                jer=active.sum() - iou[linear_sum_assignment(-iou)].sum(),
                swaps=int(np.any(align[0] != ab[0]) or np.any(align[1] != ab[1])),
            )
            data.append(row)
            if active.any():
                for j in np.flatnonzero(active):
                    spks.append(
                        [
                            recording,
                            key,
                            j,
                            int(y[:, j].sum()),
                            recall[j],
                            int(recovered[:, j].sum()),
                            int(loss[:, j].sum()),
                        ]
                    )
                for j, b, e in runs:
                    i = np.searchsorted([25, 50, 75, 100, 200], e - b)
                    buckets[key, "seconds", int(i)] += [
                        1,
                        e - b,
                        aligned[b:e, j].sum(),
                        recovered[b:e, j].sum(),
                    ]
                if wk.any():
                    for axis, values, edges in [
                        ("dB", gap, [3, 6, 12, 18, 24]),
                        ("deg", sep, [15, 30, 60, 90]),
                    ]:
                        for i in range(len(edges) + 1):
                            sel = (
                                np.searchsorted(edges, values, side="right") == i
                            ) & wk
                            buckets[key, axis, i] += [
                                len(blocks(sel)),
                                sel.sum(),
                                (weak[sel] & aligned[sel]).sum(),
                                (weak[sel] & recovered[sel]).sum(),
                            ]
        print(recording, flush=True)

    def write(s, rows):
        with open(OUT / f"{dataset}_{s}.csv", "w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    write("paired", data)
    write("utility", audit)
    write(
        "conditions",
        [
            dict(
                model=k,
                condition=t,
                bin=i,
                events=v[0],
                frames=v[1],
                correct=v[2],
                recovered=v[3],
            )
            for (k, t, i), v in buckets.items()
        ],
    )
    with open(OUT / f"{dataset}_speakers.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            ["recording", "model", "column", "frames", "recall", "recovered", "damaged"]
        )
        w.writerows(spks)
    calibration = {}
    for name in ["rec", "damage", "false", "miss"]:
        y, p = np.concatenate([x for k, x in cal if k == name]).T
        calibration[name] = dict(
            n=len(y),
            observed=float(y.mean()),
            expected=float(p.mean()),
            mse=float(((y - p) ** 2).mean()),
            correlation=float(np.corrcoef(y, p)[0, 1]),
        )
    (OUT / f"{dataset}_calibration.json").write_text(json.dumps(calibration, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        score(s)
