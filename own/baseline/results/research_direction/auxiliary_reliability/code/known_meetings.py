"""Independent fixed-score transfer test on constructed overlaps of verified real NOTSOFAR array recordings."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import webrtcvad

from context import OUT, FS, UNKNOWN, stable
from auxlib import manifests
from extract_aux import Reference
from blind_features import pcm
from signals import scan, stft, BAND
from ownership import outputs
from stream_io import raw_block, beam_pair
from negative_controls import score_pairs
from meetings import make_selection, best_match


def one(item):
    row, _, _ = item
    sid = row["session"]
    rec = dict(raw=row["files"], dataset="notsofar")
    ref = Reference(rec, META["notsofar", sid], None)
    if not ref.available:
        return []
    by_person = {}
    for k in range(ref.cover.shape[1]):
        solo = []
        choices = np.flatnonzero((ref.cover[:, k] >= 0.9) & ((ref.cover > 0.01).sum(1) == 1))
        for b in sorted(choices, key=lambda n: stable(f"measured/{sid}/{n}"))[:45]:
            if b < 1 or b >= len(ref.cover) - 1:
                continue
            a = ref.grid.reshape(-1, ref.cover.shape[1])[b * 100 - 25 : (b + 1) * 100 + 25]
            if a.any(0).sum() != 1:
                continue
            x = raw_block(rec, int(b))
            ct = ref.interval(int(b))[2048 : 2048 + FS]
            agreement = best_match(x[:, 0], ct)
            if (
                np.std(x[:, 0]) >= 0.001
                and agreement.argmax() == k
                and agreement[k] >= 0.25
                and agreement[k] - np.max(np.delete(agreement, k)) >= 0.06
            ):
                solo.append((int(b), x))
                if len(solo) == 4:
                    break
        if solo:
            by_person[k] = solo
    used = set()
    cases = []
    for trial in range(6):
        available = [(k, b, w) for k, rows in by_person.items() for b, w in rows if b not in used]
        available.sort(key=lambda q: stable(f"pair/{sid}/{trial}/{q[1]}"))
        if not available:
            break
        i, b, a = available[0]
        alt = next((q for q in available if q[0] != i and abs(q[1] - b) > 3), None)
        if alt is None:
            break
        j, c, z = alt
        used.update([b, c])
        snr = [-6, 0, 6][trial % 3]
        z = z * (np.std(a[:, 0]) / np.std(z[:, 0])) * 10 ** (snr / 20)
        scale = min(1.0, 0.88 / max(abs(a + z).max(), 1e-10))
        a = a * scale
        z = z * scale
        mixture = a + z
        array = pcm(mixture[:, [0, 1, 3, 5]])
        features, _ = scan(array, webrtcvad.Vad(2), webrtcvad.Vad(2))
        actual, op = outputs(stft(array), features["angle"])
        images = np.stack([op(stft(field[:, [0, 1, 3, 5]] * 32768))[BAND] for field in (a, z)])
        err = float(
            np.linalg.norm(actual[BAND] - images.sum(0)) / max(np.linalg.norm(actual[BAND]), 1e-9)
        )
        power = (abs(images) ** 2).sum((1, 3))
        part = power / np.maximum(power.sum(0), 1e-10)
        idx = part.argmax(0)
        y = beam_pair(mixture)[0]
        label = UNKNOWN
        if min(part.max(0)) >= 0.65 and err < 0.01:
            if idx[0] != idx[1]:
                label = "DISTINCT"
            elif part[:, 1].max() >= 0.90:
                label = "LEAKAGE"
        cases.append(
            (
                dict(
                    session=sid,
                    room=row["room"],
                    trial=trial,
                    first=b,
                    second=c,
                    first_wearer=i,
                    second_wearer=j,
                    relative_db=snr,
                    primary_share=part[:, 0].max(),
                    aux_share=part[:, 1].max(),
                    additive_relative_error=err,
                    label=label,
                ),
                mixture,
                y,
            )
        )
    return score_pairs(cases).to_dict("records") if cases else []


if __name__ == "__main__":
    META = manifests()
    with ProcessPoolExecutor(3) as pool:
        groups = list(pool.map(one, [i for i in make_selection() if i[1] == "other_meetings"]))
    pd.DataFrame([r for group in groups for r in group]).to_csv(
        OUT / "known_meeting_mixtures.csv", index=False
    )
