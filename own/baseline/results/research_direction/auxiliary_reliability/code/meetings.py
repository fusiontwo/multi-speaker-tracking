"""Inventory separate capture devices; audit historical and out-of-cohort real proposals with close-talk proxies."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

from context import FS, OUT, PRE, SPRINT, UNKNOWN, load, stable
from auxlib import manifests, digest
from extract_aux import Reference, label
from stream_io import raw_block, beam_pair
from negative_controls import score_pairs


def make_selection():
    old = pd.read_csv(PRE / "anchors.csv").query("dataset=='notsofar'")
    old_meetings = set(old.session)
    rows = []
    for row in load(SPRINT / "audio_cohort.json"):
        sid = row["session"]
        old_set = old[old.session == sid]
        if sid in old_meetings:
            blocks = list(old_set.block)
            cohort = "historical95"
        else:
            events = pd.read_csv(SPRINT / "blind" / row["split"] / (sid + ".csv.gz"))
            picks = events.query("policy=='immediate' and branch==1").block.unique().tolist()
            blocks = sorted(picks, key=lambda b: stable(f"extension/{sid}/{b}"))[:8]
            cohort = "other_meetings"
        rows.append((row, cohort, sorted(blocks)))
    return rows


def best_match(y, ct):
    size = len(y)
    correlations = []
    for source in ct.T:
        v = signal.correlate(y, source, mode="full", method="fft")
        p = size - 1
        start = max(0, p - 800)
        stop = min(len(v), p + 801)
        correlations.append(
            abs(v[start:stop]).max() / max(float(np.linalg.norm(y) * np.linalg.norm(source)), 1e-10)
        )
    return np.array(correlations)


def one(item):
    row, cohort, blocks = item
    sid = row["session"]
    meta = META["notsofar", sid]
    rec = dict(raw=row["files"], dataset="notsofar")
    ref = Reference(rec, meta, None)
    directory = Path(rec["raw"][0]).parents[1]
    paths = [Path(p) for p in ref.paths if p]
    arrays = [p.name for p in directory.glob("mc_*") if len(list(p.glob("ch*.wav"))) >= 7]
    evidence = dict(
        session=sid,
        cohort=cohort,
        proposal_count=len(blocks),
        room=row["room"],
        wearable_count=len(paths),
        wearables_ready=ref.available,
        far_arrays="|".join(sorted(arrays)),
        transcript=(directory / "gt_transcription.json").is_file(),
        devices=(directory / "devices.json").is_file(),
        isolated_source_images=len(list(directory.rglob("*spk_reverb*"))),
        microphone=rec["raw"][0],
        wearables="|".join(str(p) for p in paths),
        transcript_sha256=digest(directory / "gt_transcription.json"),
    )
    if not blocks:
        return evidence, []
    reference_checks = []
    cases = []
    # Calibrate wearer-relative gain on a different, annotation-solo subset in the same meeting.
    gain = np.full(len(paths), np.nan)
    for k in range(len(paths)):
        solo = np.flatnonzero((ref.cover[:, k] >= 0.9) & ((ref.cover > 0.01).sum(1) == 1))
        solo = [b for b in solo if all(abs(int(b) - t) > 1 for t in blocks)]
        solo = sorted(solo, key=lambda b: stable(f"wearer/{sid}/{k}/{b}"))[:12]
        values = (
            [np.mean(ref.interval(int(b))[2048 : 2048 + FS, k] ** 2) for b in solo]
            if ref.available
            else []
        )
        if len(values) >= 3:
            gain[k] = np.median(values)
    for b in blocks:
        x = raw_block(rec, b)
        y, _ = beam_pair(x)
        ctx = ref.interval(b)
        status = UNKNOWN
        basis = "insufficient ownership evidence"
        valid = None
        gap = None
        minimum = None
        owner = -1
        backup = UNKNOWN
        if ctx is not None:
            prior = label(ref, b, x, y, ctx)
            backup = prior["label"]
            if backup in ("DISTINCT", "LEAKAGE"):
                status = backup
                basis = "strict independent conditional near-field and ownership witnesses"
            ct = ctx[2048 : 2048 + FS]
            live = np.flatnonzero(
                ref.grid.reshape(-1, len(paths))[max(0, b * 100 - 25) : (b + 1) * 100 + 25].any(0)
            )
            if len(live) == 1 and np.isfinite(gain).all() and ref.cover[b, live[0]] >= 0.75:
                owner = int(live[0])
                rel = np.mean(ct**2, axis=0) / np.maximum(gain, 1e-12)
                gap = float(
                    10 * np.log10(max(rel[owner], 1e-14) / max(np.max(np.delete(rel, owner)), 1e-14))
                )
                vals = [
                    best_match(w[j : j + FS // 2], ct[j : j + FS // 2])
                    for j in [0, FS // 2]
                    for w in y.T
                ]
                minimum = float(min(v[owner] for v in vals))
                valid = all(
                    v.argmax() == owner and v[owner] - np.max(np.delete(v, owner)) >= 0.04 for v in vals
                )
                if gap >= 6 and minimum >= 0.18 and valid:
                    if status == "DISTINCT":
                        status = UNKNOWN
                        basis = "conflicting witnesses"
                    else:
                        status = "LEAKAGE"
                        basis = (
                            "guarded singleton, calibrated wearer and two half-block waveform matches"
                        )
        ident = f"{sid}@{b:04d}"
        info = dict(
            candidate=ident,
            session=sid,
            room=row["room"],
            block=b,
            cohort=cohort,
            label=status,
            source_kind="real close-talk proxy",
            basis=basis,
            legacy_witness=backup,
            wearer=owner,
            wearer_gap_db=gap,
            min_segment_match=minimum,
            all_owners_agree=valid,
            annotated_overlap=float(ref.simultaneous[b]),
        )
        cases.append((info, x, y))
    scored = score_pairs(cases)
    return evidence, scored.to_dict("records")


if __name__ == "__main__":
    META = manifests()
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(one, make_selection()))
    pd.DataFrame([r for r, _ in results]).to_csv(OUT / "meeting_inventory.csv", index=False)
    pd.DataFrame([row for _, rows in results for row in rows]).to_csv(
        OUT / "meeting_cases.csv", index=False
    )
