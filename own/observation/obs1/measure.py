"""Calibrated pair retrieval from the A1 mono WAVs. Run with the baseline lseend environment."""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "baseline/observations/uma16-n01"))
from analyze import BACK, CONTEXT, END_GAP, FFT, FS, HOP, read_json, reference, write_csv
from overlap_levels import track_power
from paper_figures import DEFAULT_NIGHT

FREQ = np.fft.rfftfreq(FFT, 1 / FS)
BAND = (FREQ >= 300) & (FREQ <= 3200)
WINDOW = np.hanning(FFT)
PAIRS = np.array(list(itertools.combinations(range(9), 2)))


def spectrum(waves, frame, hops):
    idx = frame + np.arange(hops)[:, None] * HOP + np.arange(FFT)
    data = np.stack([w[idx] for w in waves], axis=-1) / 2**31
    return np.fft.rfft(data * WINDOW[None, :, None], axis=1)[:, BAND, :]


def template(waves, frame):
    # Dominant complex spatial mode of the isolated sweep and its early tail.
    x = spectrum(waves, frame - 160, 60).transpose(1, 2, 0)
    _, vectors = np.linalg.eigh(x @ x.conj().swapaxes(1, 2))
    return vectors[:, :, -1]


def projection_scores(x, templates, cross, verify=False):
    # templates [freq, mic, seat] have unit norm. For each candidate pair,
    # Gram-Schmidt gives an orthonormal basis for its two-dimensional span.
    z = x.transpose(1, 0, 2) @ templates.conj()
    power = (abs(z) ** 2).mean(axis=1)
    first, second = PAIRS.T
    residual = z[:, :, second] - z[:, :, first] * cross.conj()[:, None, :]
    joint = (power[:, first] + (abs(residual) ** 2).mean(axis=1) / (1 - abs(cross) ** 2)).sum(axis=0)
    if verify:
        # Direct least-squares projection for all 36 pairs, independent of the scalar formula.
        expected = []
        for i, j in PAIRS:
            q, _ = np.linalg.qr(templates[:, :, [i, j]])
            expected.append((abs(x.transpose(1, 0, 2) @ q.conj()) ** 2).mean(axis=1).sum())
        np.testing.assert_allclose(joint, expected, rtol=1e-9)
    return power.sum(axis=0), joint


def run():
    ep = DEFAULT_NIGHT / "episodes/A1"
    pdir = DEFAULT_NIGHT.parent / "programs" / read_json(DEFAULT_NIGHT / "plan.json")["source"]
    prog, qc, meta = [read_json(p) for p in (pdir / "program.json", ep / "qc.json", ep / "episode.json")]
    assert prog["sha256"] == meta["program_sha256"] and not meta["gains"] and qc["verdict"] == "pass"
    slots = sorted(qc["slots"], key=lambda s: s["slot"])
    assert [s["slot"] for s in slots] == [f"S{i:02}" for i in range(1, 10)]
    waves = []
    for i in range(1, 17):
        fs, w = wavfile.read(ep / "unzipped_16channel" / f"A1-mic-{i:02}.wav", mmap=True)
        assert fs == FS and w.shape == (qc["capture_frames"],) and w.dtype == np.int32
        waves.append(w)

    start, end = [np.stack([template(waves, s[k]["frame"]) for s in slots], axis=2) for k in ("start", "end")]
    cos2 = abs(start.conj().swapaxes(1, 2) @ end) ** 2
    first, second = PAIRS.T
    cross = (start[:, :, first].conj() * start[:, :, second]).sum(axis=1)
    assert np.max(abs(cross)) < 1 - 1e-8
    write_csv(OUT / "sweep_similarity.csv", [
        dict(frequency_hz=f, start_seat=i+1, end_seat=j+1, squared_similarity=cos2[k, i, j])
        for k, f in enumerate(FREQ[BAND]) for i, j in itertools.product(range(9), repeat=2)])

    ends = np.arange(FS // 10, len(waves[0]) + 1, FS // 10)
    ref, stable = reference(ends, prog, qc)
    keep = stable & (ref.sum(axis=1) == 2)
    ends, ref = ends[keep], ref[keep, :9]
    people = {p["id"]: p for p in prog["participants"]}
    power = np.zeros_like(ref, dtype=float)
    for k, slot in enumerate(slots):
        pid = slot["participant"]
        use = ref[:, k]
        if not use.any():
            continue
        power[use, k] = track_power(pdir / f"{pid}.flac", ends[use], people[pid]["markers_s"], slot)
    # Use the first eligible window of the depicted seat pair, regardless of predictions.
    excerpt_index = np.flatnonzero(ref[:, 1] & ref[:, 6])[0]
    score_rows = []
    rows = []
    for k, frame in enumerate(ends):
        seats = np.flatnonzero(ref[k])
        p = power[k, seats]
        assert np.all(p > 0)
        x = spectrum(waves, frame - BACK, CONTEXT)
        single_scores, pair_scores = projection_scores(x, start, cross, verify=k % 250 == 0 or k == excerpt_index)
        top = np.argsort(-single_scores, kind="stable")[:2]
        joint = PAIRS[np.argmax(pair_scores)]
        if k == excerpt_index:
            band_energy = (np.abs(x) ** 2).mean(axis=0).sum()
            for method, candidates, scores in (
                ("individual", np.arange(9)[:, None], single_scores), ("joint", PAIRS, pair_scores)
            ):
                assert band_energy > 0 and np.all((scores >= 0) & (scores <= band_energy * (1 + 1e-12)))
                for candidate, score in zip(candidates, scores):
                    score_rows.append(dict(
                        end_frame=frame, start_s=(frame - BACK) / FS, stop_s=(frame - END_GAP) / FS,
                        truth_a=seats[0]+1, truth_b=seats[1]+1, method=method,
                        candidate="+".join(str(i+1) for i in candidate), projected_energy=score,
                        band_energy=band_energy, explained_pct=100 * score / band_energy))

        rows.append(dict(end_frame=frame, seat_a=seats[0]+1, seat_b=seats[1]+1,
                         stronger_seat=seats[p.argmax()]+1, level_gap_db=10*np.log10(p.max()/p.min()),
                         ranked_first=top[0]+1, ranked_second=top[1]+1, joint_a=joint[0]+1, joint_b=joint[1]+1))
    write_csv(OUT / "pair_windows.csv", rows)
    write_csv(OUT / "excerpt_scores.csv", score_rows)


if __name__ == "__main__":
    run()
