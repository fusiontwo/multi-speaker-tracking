"""Actual non-proposal, low-energy array outputs. These controls are excluded from all verifier training and performance metrics."""

from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import json
from auxlib import OUT, STEMS, cid, manifests, read, stable
from extract_aux import Reference, label
from stream_io import raw_block, beam_pair


def one(pair):
    sid, candidates = pair
    rec = RECS[sid]
    ref = Reference(rec, RAW["libricss", sid], MAP[sid])
    allowed = [b for b in range(2, len(ref.cover) - 2) if b not in candidates]
    sample = sorted(allowed, key=lambda b: stable(f"quiet/{sid}/{b}"))[:30]
    opts = []
    for b in sample:
        x = raw_block(rec, b)
        y, e = beam_pair(x)
        opts.append((float(np.mean(y[:, 1] ** 2)), b, x, y, e))
    _, b, x, y, e = min(opts, key=lambda v: v[0])
    r = label(ref, b, x, y, ref.interval(b), e)
    return dict(
        session=sid,
        block=b,
        candidate=cid(sid, b),
        model="directional",
        split=rec["split"],
        candidate_gate=False,
        **r,
    )


if __name__ == "__main__":
    RECS = read(OUT / "recordings.json")
    RAW = manifests()
    MAP = {r["session"]: r for r in map(json.loads, STEMS.open())}
    d = pd.read_csv(OUT / "anchors.csv")
    items = [
        (k, set(d.loc[d.session == k, "block"])) for k, r in RECS.items() if r["dataset"] == "libricss"
    ]
    with ProcessPoolExecutor(3) as pool:
        v = list(pool.map(one, items))
    pd.DataFrame(v).to_csv(OUT / "quiet_controls.csv", index=False)
