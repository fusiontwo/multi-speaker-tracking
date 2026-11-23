"""Blindly validate the new source witness against exact source contributions, including ambiguous outputs."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import webrtcvad

from context import FS, OUT, PRE, UNKNOWN, load, stable
from auxlib import STEMS, manifests
from extract_aux import Reference
from blind_features import pcm
from signals import scan, stft, BAND
from ownership import outputs
from stream_io import slice_audio
from adjudicate import assess, arbitrate, MICS, PAD


def one(sid):
    rec = RECS[sid]
    ref = Reference(rec, META["libricss", sid], MAPPING[sid])
    choices = {}
    for b in range(2, len(ref.cover) - 2):
        solo = np.flatnonzero(ref.grid[b - 1 : b + 2].any((0, 1)))
        if len(solo) == 1 and ref.cover[b, solo[0]] >= 0.95:
            choices[b] = solo[0]
    blocks = sorted(choices, key=lambda b: stable(f"witness/{sid}/{b}"))
    used = set()
    pairs = []
    for b in blocks:
        if b in used:
            continue
        c = next(
            (v for v in blocks if v not in used and choices[v] != choices[b] and abs(v - b) > 4), None
        )
        if c is None:
            break
        used.update([b, c])
        pairs.append([b, c])
        if len(pairs) == 6:
            break
    results = []
    for trial, pair in enumerate(pairs):
        fields = []
        stems = []
        for j, b in enumerate(pair):
            raw = slice_audio(rec["raw"][0], (b - 1) * FS, 3 * FS)
            dry = slice_audio(rec["stem"], (b - 1) * FS - PAD, 3 * FS + 2 * PAD, ref.mapped)
            k = choices[b]
            if np.std(dry[FS + PAD : 2 * FS + PAD, k]) < 0.002:
                break
            gain = (0.02 / max(float(np.std(raw[FS : 2 * FS, 0])), 1e-6)) * 10 ** (
                ([-6, 0, 6][trial % 3] if j else 0) / 20
            )
            fields.append(raw * gain)
            stems.append(dry[:, k] * gain)
        if len(fields) != 2:
            continue
        raw = sum(fields)
        scale = min(1, 0.85 / max(abs(raw).max(), 1e-8))
        raw *= scale
        source = np.column_stack(stems) * scale
        quant = pcm(raw[FS : 2 * FS, MICS])
        features, _ = scan(quant, webrtcvad.Vad(2), webrtcvad.Vad(2))
        _, operator = outputs(stft(quant), features["angle"])
        images = np.stack(
            [operator(stft(x[FS : 2 * FS, MICS] * scale * 32768))[BAND, :, 3:98] for x in fields]
        )
        powers = (abs(images) ** 2).sum((1, 3))
        fractions = powers / np.maximum(powers.sum(0), 1e-10)
        winners = fractions.argmax(0)
        purity = fractions.max(0)
        truth = UNKNOWN
        if min(purity) >= 0.65:
            if winners[0] != winners[1]:
                truth = "DISTINCT"
            elif purity[1] >= 0.90:
                truth = "LEAKAGE"
        for variant, expected, y in [
            ("known_contributions", truth, source),
            ("wrong_clock", UNKNOWN, np.roll(source, FS // 2, axis=0)),
        ]:
            result = assess(raw, y, np.ones((100, 2), dtype=bool))
            assigned, _ = arbitrate(UNKNOWN, [result["ctf_label"], result["singleton_label"]])
            results.append(
                dict(
                    session=sid,
                    parent=rec["parent"],
                    split=rec["split"],
                    trial=trial,
                    first=pair[0],
                    second=pair[1],
                    kind=variant,
                    expected=expected,
                    assigned=assigned,
                    primary_purity=purity[0],
                    aux_purity=purity[1],
                )
            )
    return results


if __name__ == "__main__":
    RECS = load(PRE / "recordings.json")
    META = manifests()
    MAPPING = {r["session"]: r for r in map(json.loads, STEMS.open())}
    with ProcessPoolExecutor(4) as pool:
        values = list(pool.map(one, [s for s, r in RECS.items() if r["dataset"] == "libricss"]))
    pd.DataFrame([r for group in values for r in group]).to_csv(
        OUT / "witness_controls.csv", index=False
    )
