"""Independent reference check using wearable-dominant TF cells, word timing, and another physical array."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from context import FS, OUT, UNKNOWN, load, stable
from auxlib import manifests
from extract_aux import Reference
from stream_io import raw_block, beam_pair, slice_audio
from signals import stft, BAND
from witness import aligned_stems
from meetings import make_selection, best_match


def confirmed_share(wave, ct, activity, gains, raw):
    ids, _, _, aligned = aligned_stems(raw, ct)
    row = {"tf_verdict": UNKNOWN}
    if len(ids) < 1 or not np.isfinite(gains[ids]).all():
        return row
    z = stft(aligned)[BAND, :, :100]
    w = stft(wave)[BAND, :, :100]
    strengths = abs(z) ** 2 / np.maximum(gains[ids][None, :, None], 1e-10)
    winner = strengths.argmax(1)
    top = strengths.max(1)
    second = np.sort(strengths, axis=1)[:, -2, :] if len(ids) > 1 else np.zeros_like(top)
    exclusive = (top >= 4 * np.maximum(second, 1e-9)) & (top > 1e-5)
    masks = np.stack([exclusive & (winner == j) & activity[:, k][None, :] for j, k in enumerate(ids)])
    owners = []
    for out, name in enumerate(["primary", "aux"]):
        y = w[:, out]
        power = abs(y) ** 2
        fraction = (masks * power[None]).sum((1, 2)) / max(power.sum(), 1e-12)
        k = int(np.argmax(fraction))
        coverage = fraction[k]
        mask = masks[k]
        source = z[:, k, :]
        error = total = 0.0
        # Out-of-fold coherence, assessed only on independently selected wearer-exclusive cells.
        for fold in [0, 1]:
            time = np.arange(100)
            test = (time // 20) % 2 == fold
            train = (~test) & (time % 20 >= 3) & (time % 20 <= 16)
            weight = mask[:, train]
            pred = np.sum(weight * y[:, train] * source[:, train].conj(), 1) / np.maximum(
                np.sum(weight * abs(source[:, train]) ** 2, 1), 1e-10
            )
            error += float(
                np.sum(mask[:, test] * abs(y[:, test] - pred[:, None] * source[:, test]) ** 2)
            )
            total += float(np.sum(mask[:, test] * power[:, test]))
        coh = 1 - error / max(total, 1e-12)
        row.update(
            {
                name + "_wearer": int(ids[k]),
                name + "_exclusive_fraction": float(coverage),
                name + "_heldout_coherence": coh,
            }
        )
        owners.append(int(ids[k]) if coverage >= 0.60 and coh >= 0.25 else -1)
    p, q = owners
    if min(p, q) >= 0:
        if p != q and (activity[:, p] & activity[:, q]).mean() >= 0.20:
            row["tf_verdict"] = "DISTINCT"
        elif p == q and row["aux_exclusive_fraction"] >= 0.85:
            row["tf_verdict"] = "LEAKAGE"
    return row


def one(item):
    entry, cohort, blocks = item
    sid = entry["session"]
    rec = {"raw": entry["files"], "dataset": "notsofar"}
    ref = Reference(rec, META["notsofar", sid], None)
    group = KNOWN.get(sid)
    exclude = set(blocks)
    if group is not None:
        exclude.update(group["first"])
        exclude.update(group.second)
    directory = Path(entry["files"][0]).parents[1]
    paths = [
        p / "ch0.wav"
        for p in sorted(directory.glob("mc_*"))
        if p.name != Path(entry["files"][0]).parent.name
    ]
    other = next((p for p in paths if p.exists()), None)
    order = {Path(p).name: k for k, p in enumerate(ref.paths)}
    word = np.zeros_like(ref.grid).reshape(-1, len(order))
    for utter in load(directory / "gt_transcription.json"):
        k = order[Path(utter["ct_wav_file_name"]).name]
        for _, start, end in utter["word_timing"]:
            word[
                max(0, int(np.ceil(100 * start - 0.5))) : min(len(word), int(np.ceil(100 * end - 0.5))),
                k,
            ] = True
    word = word.reshape(ref.grid.shape)
    gain = np.full(len(order), np.nan)
    for k in range(len(order)):
        choices = np.flatnonzero((ref.cover[:, k] >= 0.9) & ((ref.cover > 0.01).sum(1) == 1))
        solo = [b for b in choices if all(abs(int(b) - t) > 1 for t in exclude)]
        vals = [
            np.mean(ref.interval(int(b))[2048 : 2048 + FS, k] ** 2)
            for b in sorted(solo, key=lambda b: stable(f"tf-solo/{sid}/{b}"))[:12]
        ]
        if len(vals) >= 3:
            gain[k] = np.median(vals)
    real = []
    controls = []
    for b in blocks:
        x = raw_block(rec, b)
        y = beam_pair(x)[0]
        ct = ref.interval(b)
        if ct is None:
            continue
        row = confirmed_share(y, ct, word[b], gain, x[:, 0])
        row.update(
            session=sid,
            block=b,
            cohort=cohort,
            other_capture=str(other) if other else None,
            word_overlap=(word[b].sum(1) >= 2).mean(),
        )
        if other:
            far = slice_audio(other, b * FS, FS)[:, 0]
            halves = [
                best_match(far[t : t + FS // 2], ct[2048 + t : 2048 + t + FS // 2]) for t in (0, FS // 2)
            ]
            row.update(
                other_top_first=int(halves[0].argmax()),
                other_top_second=int(halves[1].argmax()),
                other_min_match=min(v.max() for v in halves),
            )
        real.append(row)
    if group is not None:
        for r in group.itertuples():
            a = raw_block(rec, r.first)
            z = raw_block(rec, r.second)
            gain2 = np.std(a[:, 0]) / np.std(z[:, 0]) * 10 ** (r.relative_db / 20)
            scale = min(1.0, 0.88 / max(abs(a + gain2 * z).max(), 1e-10))
            x = (a + gain2 * z) * scale
            pair = beam_pair(x)[0]
            ctx = (ref.interval(r.first) + gain2 * ref.interval(r.second)) * scale
            active = word[r.first] | word[r.second]
            for kind, reference in [("correct", ctx), ("wrong_clock", np.roll(ctx, FS // 2, axis=0))]:
                row = confirmed_share(pair, reference, active, gain, x[:, 0])
                controls.append(
                    dict(
                        session=sid,
                        trial=r.trial,
                        kind=kind,
                        expected=r.label if kind == "correct" else UNKNOWN,
                        **row,
                    )
                )
    return real, controls


if __name__ == "__main__":
    META = manifests()
    KNOWN = dict(tuple(pd.read_csv(OUT / "known_meeting_mixtures.csv").groupby("session")))
    with ProcessPoolExecutor(3) as pool:
        groups = list(pool.map(one, make_selection()))
    pd.DataFrame([r for g, _ in groups for r in g]).to_csv(OUT / "crossview_real.csv", index=False)
    pd.DataFrame([r for _, g in groups for r in g]).to_csv(OUT / "crossview_controls.csv", index=False)
