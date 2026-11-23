"""Held-out equal-energy counterfactual. Keep the same primary and seven microphones; change only who supplies the auxiliary."""

from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy import signal
import json
from auxlib import FS, MODES, OUT, STEMS, TMP, manifests, read, save, stable
from extract_aux import Reference
from stream_io import raw_block
from blind_features import acoustic, spatial, Embeddings
from verify_aux import score_table
from metrics_aux import metrics, contrasts


def guard_sources(s, b):
    return {
        u["source_utterance_id"]
        for u in s["utterances"]
        if u["end"] > b - 3.15 and u["start"] < b + 1.15
    }


def controlled(pair):
    sid, row = pair
    rr = RAW["libricss", sid]
    ref = Reference(row, rr, MAP[sid])
    rng = np.random.default_rng(int(stable("paired" + sid)[:8], 16))
    solo = (ref.cover.max(1) >= 0.95) & ((ref.cover > 0.005).sum(1) == 1)
    workers = []
    for b in rng.permutation(np.flatnonzero(solo)):
        if guard_sources(rr, b) & BANNED:
            continue
        workers.append((int(b), int(ref.cover[b].argmax())))
    silent = [
        int(b)
        for b in rng.permutation(np.flatnonzero(ref.silence))
        if 1 < b < len(ref.grid) - 2 and ref.grid[b - 1 : b + 2].sum() == 0
    ]
    rows = []
    clips = []
    used = set()
    sos = signal.butter(3, [220, 3900], btype="bandpass", fs=FS, output="sos")
    for episode in range(4):
        choice = None
        for a, ap in workers:
            if a in used:
                continue
            for b, bp in workers:
                if b not in used and ap != bp and abs(a - b) >= 5:
                    choice = (a, b)
                    break
            if choice:
                break
        if not choice:
            break
        a, b = choice
        used.update(choice)
        aa = raw_block(row, a)
        bb = raw_block(row, b)
        aa = aa * (0.023 / max(float(np.std(aa[:, 0])), 1.0e-5))
        bb = bb * (0.023 / max(float(np.std(bb[:, 0])), 1.0e-5))
        mix = aa + bb
        p = aa[:, 0] + 0.15 * bb[:, 0]
        streams = [("DISTINCT", bb[:, 0] + 0.10 * aa[:, 0]), ("LEAKAGE", aa[:, 0] + 0.10 * bb[:, 0])]
        noise_block = None
        while silent:
            nb = silent.pop()
            ctx = ref.interval(nb)
            noise = raw_block(row, nb)[:, 0]
            if (
                ctx is not None
                and np.sqrt(np.mean(ctx**2, axis=0)).max() < 1.0e-4
                and np.std(noise) > 1.0e-5
            ):
                streams.append(("ARTIFACT", noise))
                noise_block = nb
                break
        for outcome, src in streams:
            q = signal.sosfilt(sos, src)
            q[111:] += 0.26 * q[:-111].copy()
            q = (q * (0.02 / max(np.sqrt(np.mean(q**2)), 1.0e-12))).astype("float32")
            assert abs(np.sqrt(np.mean(q**2)) - 0.02) < 1.0e-6
            wave = np.column_stack([p, q])
            fields = acoustic(wave) | spatial(mix, wave)
            rows.append(
                dict(
                    id=f"{sid}:{episode}:{outcome}",
                    session=sid,
                    parent=row["parent"],
                    trial=episode,
                    block_a=a,
                    block_b=b,
                    ambient_block=noise_block if outcome == "ARTIFACT" else None,
                    label=outcome,
                    aux_rms=float(np.sqrt(np.mean(q**2))),
                    **fields,
                )
            )
            clips.append(wave)
    if rows:
        with TemporaryDirectory(dir=TMP) as t:
            emb = Embeddings(t).batch(clips)
        for r, e in zip(rows, emb):
            r.update(e)
    return rows


def main():
    global RECS, RAW, MAP, BANNED
    a = pd.read_csv(OUT / "anchors.csv")
    RECS = read(OUT / "recordings.json")
    RAW = manifests()
    MAP = {r["session"]: r for r in map(json.loads, STEMS.open())}
    BANNED = set()
    for v in a[a.purged_keep & a.split.isin(["train", "dev"])].itertuples():
        BANNED.update(guard_sources(RAW["libricss", v.session], v.block))
    with ProcessPoolExecutor(3) as ex:
        parts = list(
            ex.map(
                controlled,
                [
                    (sid, q)
                    for sid, q in RECS.items()
                    if q["dataset"] == "libricss" and q["split"] == "test"
                ],
            )
        )
    d = pd.DataFrame([r for group in parts for r in group])
    w = read(OUT / "verifier.json")
    out = []
    for m in MODES:
        q = d.copy()
        q["policy"] = m
        if m == "No Verification":
            q["score"] = 1.0
            q["decision"] = "ACCEPT"
        else:
            v, _ = score_table(q, w, m)
            q["score"] = v
            q["decision"] = np.where(v >= w["models"][m]["threshold"], "ACCEPT", "REJECT")
        out.append(q)
    z = pd.concat(out)
    z.to_csv(OUT / "paired_sources.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    save(
        OUT / "paired_sources.json",
        dict(
            n=len(d),
            episodes=d[["session", "trial"]].drop_duplicates().shape[0],
            counts=d.label.value_counts().to_dict(),
            policies={m: metrics(z[z.policy == m], m) for m in MODES},
            paired_delta=contrasts(z),
            boundary="Matched-RMS control using measured single-speaker array recordings. The counts field lists the available classes. These constructed outputs are outside the natural candidate set.",
        ),
    )


if __name__ == "__main__":
    main()
