"""Calibrate on development only, then score disjoint mixtures, gain conditions and source counts."""

from pathlib import Path
import sys
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import R, OUT, BASE, save
import phase_recovery_panels as P
from phase_system import (
    model_pair,
    Vad,
    activity,
    probs,
    count_features,
    count_prob,
    fit_logistic,
    gain_factors,
    components,
    peak_grid,
    decisions,
)


def controlled(split, fresh=None):
    ctx = R.build(R.SMALL)
    f = R.make_fns(ctx[1], ctx[3], ctx[0], ctx[4])
    dev = split == "config"
    if fresh is None:
        window = P.windows()[0 if dev else 1]
        files = R.train_pool_files(81, 640) if dev else R.val_pool_files(640)
    else:
        window, files = fresh
    speakers = sorted({q.parent.parent.name for q in files})
    part = set(speakers[::2])
    pool = R.load_pool([q for q in files if q.parent.parent.name in part])
    others = R.load_pool([q for q in files if q.parent.parent.name not in part])
    esc = R.load_esc({1, 2, 3, 4} if dev else {5})
    for i in range(42):
        n = 32
        kind = (
            "clean",
            "quiet_speech",
            "speech_distractor",
            "directional_noise",
            "diffuse_noise",
            "silence",
            "two_talkers",
        )[i % 7]
        rng = np.random.default_rng([38201 if fresh is None else 993247, int(dev), i])
        c = 3 + i % 6
        b = R.assemble(
            rng,
            c,
            n,
            window,
            pool,
            others if kind == "two_talkers" else esc,
            label_rir_support=True,
            source_metadata=True,
            room_metadata=fresh is not None,
        )
        speech = np.asarray(f["render"](b["spc"], b["rir"]))
        other = np.asarray(f["render"](b["dsp"], b["drir"]))

        def normalize(w, target):
            return (
                w
                * (
                    target / np.maximum(np.sqrt(np.mean(w.astype(float) ** 2, axis=(1, 2))), 1e-12)
                ).astype("f4")[:, None, None]
            )

        level = (
            10 ** (rng.uniform(-58, -40, n) / 20)
            if kind == "quiet_speech"
            else 10 ** (rng.uniform(-48, -18, n) / 20)
        )
        s = normalize(speech, level)
        d = normalize(other, level * 10 ** (-b["snr"] / 20))
        t = np.full((n, 3), np.nan)
        if kind in ("clean", "quiet_speech", "speech_distractor", "two_talkers"):
            w = s.copy()
            present = np.any(speech != 0, axis=(1, 2))
            t[present, 0] = R.source_targets(b["source_xyz"])[1][present, 0]
            if kind in ("speech_distractor", "two_talkers"):
                w += d
            if kind == "two_talkers":
                active = np.any(other != 0, axis=(1, 2))
                t[active, 1] = R.source_targets(b["distractor_xyz"])[1][active, 0]
        elif kind == "directional_noise":
            w = d
        elif kind == "silence":
            w = np.zeros_like(s)
        else:
            # Approximate an isotropic field with 32 independent waves uniformly distributed on the sphere.
            dirs = rng.normal(size=(32, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            freq = np.fft.rfftfreq(4000, 1 / 16000)
            noise = rng.normal(size=(n, 32, 4000)).astype("f4")
            sig = np.fft.rfft(noise, axis=-1)
            delays = b["mics"] @ dirs.T / 343.0
            w = np.stack(
                [
                    np.fft.irfft(
                        np.sum(sig * np.exp(-2j * np.pi * delays[:, j, :, None] * freq), axis=1), n=4000
                    )
                    for j in range(c)
                ],
                axis=-1,
            ).astype("f4")
            w = normalize(w, level)
        yield (
            w,
            b["mics"],
            t,
            ~np.isfinite(t).any(1),
            np.full(n, kind),
            b.get("room_id", np.full(n, i)),
            np.ones(n, bool),
        )


def streams(split):
    src = R.OUT.parent / "phasecoder-research-20261130" / ("synthetic-" + split)
    meta = json.loads((src / "streams.json").read_bytes())["streams"]
    for row in meta:
        path = src / row["file"]
        assert P.sha(path) == row["sha256"]
        with np.load(path) as z:
            w = z["audio"]
            seg = z["segment"]
            mask = z["mask"].astype(bool)
            az = z["azimuth_deg"]
            xyz = z["mic_coordinates_m"]
        n = len(w) // 4000
        w = w[: n * 4000].reshape(n, 4000, -1)
        frac = np.stack(
            [((seg == j) & mask)[: n * 4000].reshape(n, 4000).mean(1) for j in range(len(az))], axis=1
        )
        shift = max(1, round((np.flatnonzero(seg == 1)[0] - np.flatnonzero(seg == 0)[0]) / 4000))
        speakers = np.array([Path(v["file"]).parent.parent.name for v in row["utterances"]])
        for ov in (False, True):
            wav = w.copy()
            f = frac.copy()
            if ov:
                wav[shift:] += w[:-shift]
                f[shift:] = np.maximum(f[shift:], frac[:-shift])
            t = np.where(f >= 2 / 3, az, np.nan)
            count = np.isfinite(t).sum(1)
            people = sum(((f >= 2 / 3)[:, speakers == s]).any(1).astype(int) for s in set(speakers))
            valid = count == people
            yield (
                wav,
                np.broadcast_to(xyz, (n, *xyz.shape)),
                t,
                (f == 0).all(1),
                np.full(n, "stream_overlay" if ov else "stream_single"),
                np.full(n, 100 + row["index"]),
                valid,
            )


def extract(split, config=None, fresh=None):
    core, big, scale = model_pair()
    vad = Vad()
    chunks = []
    dummy = {"presence_threshold": 0.5}
    try:
        import itertools

        batches = (
            controlled(split, fresh)
            if fresh is not None
            else itertools.chain(controlled(split), streams(split))
        )
        for w, xyz, t, quiet, kind, rec, valid in batches:
            blocks = []
            for start in range(0, len(w), 32):
                ww = w[start : start + 32]
                n = len(ww)
                ww = np.pad(ww, ((0, 32 - n), (0, 0), (0, 0)))
                cc = np.pad(xyz[start : start + 32], ((0, 32 - n), (0, 0), (0, 0)), mode="edge").astype(
                    "f4"
                )
                m = R.mpe_batch(cc).astype("f4")
                a, b, z = map(np.asarray, core(ww, cc, m))
                v = vad(ww)
                factors = gain_factors(ww, activity(v), config or dummy)
                result = dict(
                    a=a, b=b, z=z, vad=v, rms=np.sqrt((ww**2).mean((1, 2))), peak=abs(ww).max((1, 2))
                )
                for name, gain in factors.items():
                    if name == "raw":
                        continue
                    q = ww * gain[:, None, None].astype("f4")
                    result["gain_" + name] = gain
                    result["b_" + name] = np.asarray(big(q, m))
                    result["over_" + name] = (abs(q) > 1).sum((1, 2))
                blocks.append({k: v[:n] for k, v in result.items()})
            rows = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            chunks.append(dict(**rows, t=t, quiet=quiet, kind=kind, rec=rec, valid=valid))
    finally:
        vad.close()
    return {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}


def curve(s, y):
    s = np.asarray(s)
    y = np.asarray(y, bool)
    p = y.sum()
    n = len(y) - p
    if not p or not n:
        return dict(auroc=None, auprc=None, points=[])
    ordered = np.argsort(-s, kind="stable")
    ys = y[ordered]
    ends = np.r_[np.where(np.diff(s[ordered]) != 0)[0], len(s) - 1]
    tp = np.cumsum(ys)[ends]
    fp = ends + 1 - tp
    rec = tp / p
    prec = tp / (tp + fp)
    points = [
        dict(
            threshold=float(s[ordered][ends[i]]),
            tpr=float(rec[i]),
            fpr=float(fp[i] / n),
            precision=float(prec[i]),
        )
        for i in np.unique(np.linspace(0, len(ends) - 1, min(len(ends), 101)).astype(int))
    ]
    return dict(
        auroc=float((rankdata(s)[y].sum() - p * (p + 1) / 2) / (p * n)),
        auprc=float(np.sum(np.diff(np.r_[0, rec]) * prec)),
        points=points,
    )


def threshold(s, y):
    # Maximize development balanced accuracy, including the all-negative endpoint.
    vals = np.r_[np.nextafter(float(max(s)), np.inf), np.unique(s)]
    pos = s[y]
    neg = s[~y]
    v = (len(pos) - np.searchsorted(np.sort(pos), vals)) / len(pos) + np.searchsorted(
        np.sort(neg), vals
    ) / len(neg)
    return float(vals[np.argmax(v)])


def fit(z):
    t = z["t"]
    n = np.isfinite(t).sum(1)
    ok = ((n > 0) | z["quiet"]) & z["valid"]
    active = (n > 0) & ok
    cfg = {
        "presence_threshold": threshold(activity(z["vad"])[ok], active[ok]),
        "count": fit_logistic(count_features(z["z"], z["vad"])[active], n[active] >= 2),
    }
    cfg["overlap_threshold"] = threshold(count_prob(z["z"], z["vad"], cfg)[active], n[active] >= 2)
    return cfg


def match(log, det, t, quiet, valid):
    n = np.isfinite(t).sum(1)
    kmax = max(1, int(max(det, default=0)))
    angles = peak_grid(log, kmax)
    ok = ((n > 0) | quiet) & valid
    hits = allhit = bihit = any2 = matched = refs = outputs = miss = false = 0
    err = []
    empty = 0
    for i in np.flatnonzero(ok):
        truth = t[i, np.isfinite(t[i])]
        pred = angles[i, : det[i]]
        refs += len(truth)
        outputs += len(pred)
        if len(truth) and len(pred):
            d = abs((pred[:, None] - truth + 180) % 360 - 180)
            a, b = linear_sum_assignment(d)
            e = d[a, b]
            err.extend(e.tolist())
            h = (e <= 10).sum()
        else:
            h = 0
        hits += int(h > 0)
        allhit += int(len(truth) > 0 and h == len(truth))
        bihit += int(len(truth) == 2 and h == 2)
        any2 += int(len(truth) == 2 and h > 0)
        matched += int(h)
        false += len(pred) - int(h)
        miss += len(truth) - int(h)
        empty += int(len(truth) == 0 and len(pred) > 0)
    neg = ok & (n == 0)
    active = ok & (n > 0)
    two = ((n == 2) & ok).sum()
    return dict(
        eligible=int(ok.sum()),
        active=int(active.sum()),
        quiet=int(neg.sum()),
        false_active=empty,
        coverage=float((det[active] > 0).mean()) if active.any() else None,
        fpr=float((det[neg] > 0).mean()) if neg.any() else None,
        count_accuracy=float((n[ok] == det[ok]).mean()) if ok.any() else None,
        any_hit=hits,
        all_hit=allhit,
        two=int(two),
        two_any=any2,
        two_both=bihit,
        sources=int(refs),
        predictions=int(outputs),
        source_hits=matched,
        missed_source_rate=float(miss / refs) if refs else None,
        false_sources_per_reference=float(false / refs) if refs else None,
        matched_mae=float(np.mean(err)) if err else None,
        assigned_pairs=len(err),
    )


def score(z, cfg):
    a, b, pr, t, q, ok, v = [z[k] for k in ("a", "b", "z", "t", "quiet", "valid", "vad")]
    scale = json.loads((P.OUT / "spatial-readout.json").read_bytes())["scale"]
    methods = components(a, b, pr, scale)
    k = np.isfinite(t).sum(1)
    estimated = decisions(pr, v, cfg)
    speech = activity(v) >= cfg["presence_threshold"]
    from phase_spatial_readout import fuse

    # A permuted classifier output equals applying its affine head to the permuted spatial embedding.
    perm = np.random.default_rng(1945).permutation(len(a))
    methods["shuffled_embedding"] = np.asarray(fuse(a[perm], pr, scale))
    small = P.load_params(
        BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/yaw_ce-5120.npz",
        R.build(R.SMALL)[2],
    )
    bias = np.asarray(small["dense_azimuth"]["bias"][...])
    methods["zero_embedding"] = np.asarray(fuse(np.broadcast_to(bias, a.shape), pr, scale))
    result = {}
    counts = {
        "oracle": k,
        "estimated_vad_oracle_count": np.where(speech, k, 0),
        "estimated_vad_estimated_count": estimated,
        "end_to_end": estimated,
    }
    for name, log in methods.items():
        result[name] = {tag: match(log, ct, t, q, ok) for tag, ct in counts.items()}
        if name != "physics":
            result[name]["native_argmax"] = match(log, (log.argmax(1) != 37).astype(int), t, q, ok)
    for tag in np.unique(z["kind"]):
        mask = z["kind"] == tag
        result.setdefault("conditions", {})[tag] = match(
            methods["small_physics"][mask], estimated[mask], t[mask], q[mask], ok[mask]
        )
    gains = {}
    for name in ("raw", "fixed", "rms", "peak", "speech_controlled"):
        if name == "speech_controlled":
            # Gain output for the fitted threshold is exactly either RMS-gained or raw, including on development.
            lg = np.where(speech[:, None], z["b_rms"], b)
            gain = np.where(speech, z["gain_rms"], 1.0)
        else:
            lg = b if name == "raw" else z["b_" + name]
            gain = np.ones(len(b)) if name == "raw" else z["gain_" + name]
        gains[name] = {
            rule: match(lg, decision, t, q, ok)
            for rule, decision in [
                ("native", (lg.argmax(1) != 37).astype(int)),
                ("sum", (probs(lg)[:, 37] < 0.5).astype(int)),
            ]
        }
        gains[name].update(
            background_amplified=int(((gain > 1) & q).sum()),
            quiet=int(q.sum()),
            over_fullscale_frames=int((z["peak"] * gain > 1).sum()),
        )
    detmask = ((k > 0) | q) & ok
    detection = {}
    for name, s in [
        ("silero", activity(v)),
        ("small_sum", 1 - probs(a)[:, 37]),
        ("release_sum", 1 - probs(b)[:, 37]),
    ]:
        detection[name] = curve(s[detmask], (k > 0)[detmask])
    for name, log in [("small", a), ("release", b)]:
        pp = probs(log)
        pd = probs(log[:, :37])
        active = (k > 0) & ok
        error = np.min(
            np.where(
                np.isfinite(t),
                abs((10 * log[:, :37].argmax(1)[:, None] - 180 - t + 180) % 360 - 180),
                np.inf,
            ),
            axis=1,
        )
        detection[name + "_diagnostics"] = dict(
            p_none_speech=float(pp[active, 37].mean()),
            p_none_quiet=float(pp[q, 37].mean()),
            conditional_direction_accuracy=float((error[active] <= 10).mean()),
            direction_entropy=float(
                -np.mean(np.sum(pd[active] * np.log(np.maximum(pd[active], 1e-30)), axis=1))
            ),
            activity_by_condition={
                tag: float(pp[z["kind"] == tag, 37].mean()) for tag in np.unique(z["kind"])
            },
        )
    return dict(
        methods=result,
        gain=gains,
        detection=detection,
        amplitude={
            str(tag): dict(
                rms=np.percentile(z["rms"][z["kind"] == tag], [5, 50, 95]).tolist(),
                peak=np.percentile(z["peak"][z["kind"] == tag], [5, 50, 95]).tolist(),
            )
            for tag in np.unique(z["kind"])
        },
    )


def run():
    dev = extract("config")
    cfg = fit(dev)
    dev_result = score(dev, cfg)

    def criterion(item):
        r = item[1]["native"]
        return r["any_hit"] / r["active"] - r["fpr"]

    cfg.update(
        gain=max(dev_result["gain"].items(), key=criterion)[0],
        criterion="development all-active hits minus background false-positive rate",
        model_sha=P.sha(
            next(
                (BASE / ".artifacts/env/dicow").glob(
                    "lib/python*/site-packages/silero_vad/data/silero_vad_16k_op15.onnx"
                )
            )
        ),
    )
    save("calibration.json", cfg)
    save("acoustics-config.json", dev_result)
    np.savez_compressed(OUT / "acoustics-config.npz", **dev)
    held = extract("holdout", cfg)
    save("acoustics-holdout.json", score(held, cfg))
    np.savez_compressed(OUT / "acoustics-holdout.npz", **held)


def fresh_rooms():
    import tempfile

    seed = 993247
    count = 32
    src = R.OUT.parent / "phasecoder-research-20261130"
    used = set()
    for split in ("config", "holdout"):
        manifest = json.loads((src / ("synthetic-" + split) / "streams.json").read_bytes())
        used.update(
            Path(utt["file"]).parent.parent.name
            for row in manifest["streams"]
            for utt in row["utterances"]
        )
    root = BASE / ".artifacts/data/libri-verified/LibriSpeech/test-clean"
    rng = np.random.default_rng(seed)
    files = sorted(f for f in root.rglob("*.flac") if f.parent.parent.name not in used)
    files = [files[i] for i in sorted(rng.choice(len(files), 640, replace=False))]
    cfg = json.loads((OUT / "calibration.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rir.npz"
        R.write_shard(path, ((i, R.make_room([seed, i])) for i in range(count)))
        win = R.Window()
        win.keys = [0]
        win.shards = {0: R.load_shard(path)}
        win.counts = [2 * count]
        save(
            "fresh-rooms.json",
            dict(
                room_seed=seed,
                room_ids=list(range(count)),
                rir_sha256=P.sha(path),
                calibration_sha256=P.sha(OUT / "calibration.json"),
                speakers=sorted({f.parent.parent.name for f in files}),
                excluded_stream_speakers=sorted(used),
                utterance_ids=[f.stem for f in files],
            ),
        )
        z = extract("fresh", cfg, (win, files))
    save("acoustics-fresh.json", score(z, cfg))
    np.savez_compressed(OUT / "acoustics-fresh.npz", **z)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fresh-rooms", action="store_true")
    if ap.parse_args().fresh_rooms:
        fresh_rooms()
    else:
        run()
