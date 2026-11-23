"""Known-contribution positive, negative, ambiguous and timing controls from existing real singleton images."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import json
from auxlib import FS, OUT, STEMS, manifests, read, stable
from extract_aux import Reference, raw_block, beam_pair
from blind_features import pcm
from signals import stft, BAND, scan
from ownership import outputs
from witness import classify


def one(sid):
    r = RECS[sid]
    ref = Reference(r, RAW["libricss", sid], MAP[sid])
    # Only sufficiently long solo intervals delimit isolated source images.
    good = (ref.cover.max(1) >= 0.95) & ((ref.cover > 0.005).sum(1) == 1)
    choices = np.flatnonzero(good)
    rng = np.random.default_rng(int(stable(sid)[:10], 16))
    persons = ref.cover.argmax(1)
    out = []
    for n in range(6):
        if len(set(persons[choices])) < 2:
            continue
        x = int(rng.choice(choices))
        y = int(rng.choice(choices[persons[choices] != persons[x]]))
        aa = raw_block(r, x)
        bb = raw_block(r, y)
        sa = ref.interval(x)[:, persons[x]]
        sb = ref.interval(y)[:, persons[y]]
        # Source images contain captured room noise, but the linear contribution *of each stored image* is exact.
        if min(np.std(aa[:, 0]), np.std(bb[:, 0]), np.std(sa), np.std(sb)) < 0.001:
            continue
        ga = 0.025 / max(np.std(aa[:, 0]), 0.001)
        gb = 0.025 / max(np.std(bb[:, 0]), 0.001)
        aa *= ga
        bb *= gb
        sa *= ga
        sb *= gb
        gain = 10 ** ([-6, 0, 6][n % 3] / 20)
        bb *= gain
        sb *= gain
        mx = np.max(abs(aa + bb))
        scale = min(1, 0.88 / max(mx, 1e-8))
        aa *= scale
        bb *= scale
        sa *= scale
        sb *= scale
        mixture = aa + bb
        ctx = np.column_stack([sa, sb])
        cov = np.ones(2)
        # Directional mask defined only by the blind mixture; apply that *same operator* to each isolated input.
        import webrtcvad

        pair, e = beam_pair(mixture)
        mix_int = pcm(mixture[:, [0, 1, 3, 5]])
        details, _ = scan(mix_int, webrtcvad.Vad(2), webrtcvad.Vad(2))
        z, op = outputs(stft(mix_int), details["angle"])
        images = np.stack([op(stft(src[:, [0, 1, 3, 5]] * 32768)) for src in [aa, bb]])
        energy = (abs(images[:, BAND]) ** 2).sum((1, 3))
        fractions = energy / np.maximum(energy.sum(0), 1e-8)
        win = fractions.argmax(0)
        purity = fractions.max(0)
        target = (
            "UNVERIFIABLE" if min(purity) < 0.60 else ("DISTINCT" if win[0] != win[1] else "LEAKAGE")
        )
        examples = {
            "natural directional mixture": (pair, target, ctx),
            "different measured voices": (np.column_stack([aa[:, 0], bb[:, 0]]), "DISTINCT", ctx),
            "same measured voice": (
                np.column_stack([aa[:, 0], 0.55 * aa[:, 0] + 0.04 * bb[:, 0]]),
                "LEAKAGE",
                ctx,
            ),
            "silent auxiliary": (np.column_stack([aa[:, 0], np.zeros(FS)]), "ARTIFACT", ctx),
            "mismatched reference clock": (pair, "UNVERIFIABLE", np.roll(ctx, FS // 2, axis=0)),
        }
        for kind, (waves, actual, references) in examples.items():
            z = classify(mixture[:, 0], waves, references, cov)
            out.append(
                dict(
                    session=sid,
                    split=r["split"],
                    trial=n,
                    primary_block=x,
                    second_block=y,
                    condition=kind,
                    expected=actual,
                    observed=(
                        "UNVERIFIABLE"
                        if z["label"] == "LEAKAGE"
                        and z["plausible_reference_sources"] > 1
                        and (z["aux_source_share"] < 0.85 or z["aux_unique"] - z["aux_margin"] > 0.08)
                        else z["label"]
                    ),
                    room_image_primary_purity=float(purity[0]),
                    room_image_aux_purity=float(purity[1]),
                )
            )
    return out


RECS = {}
RAW = {}
MAP = {}
if __name__ == "__main__":
    RECS = read(OUT / "recordings.json")
    RAW = manifests()
    MAP = {r["session"]: r for r in map(json.loads, STEMS.open())}
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(one, [s for s, r in RECS.items() if r["dataset"] == "libricss"]))
    pd.DataFrame([r for p in parts for r in p]).to_csv(OUT / "label_controls.csv", index=False)
