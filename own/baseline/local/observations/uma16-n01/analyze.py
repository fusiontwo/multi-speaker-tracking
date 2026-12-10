"""Reproduce the N01 waveform and slot-retrieval figures from local study data."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

FS, FFT, HOP, CONTEXT = 16000, 512, 160, 20
# 100-ms ticks lie on the hop lattice. Last complete frame starts 4 hops before tick.
BACK = ((FFT + HOP - 1) // HOP + CONTEXT - 1) * HOP
END_GAP = BACK - ((CONTEXT - 1) * HOP + FFT)
SUBSETS = ["INNER4", "CORNERS4", "SPREAD8", "FULL16"]
COLORS = ["#777777", "#c56027", "#4989a3", "#185569"]


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def intervals(segments):
    merged = []
    for lo, hi in sorted(segments):
        if hi <= lo:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return np.asarray(merged).reshape(-1, 2).T


def reference(ends, prog, qc):
    """Require exactly the same lexical speakers throughout the acoustic support.
    A different participant with even a nonlexical annotation invalidates the window.
    """
    people = {p["id"]: p for p in prog["participants"]}
    full = np.zeros((len(ends), 10), bool)
    touched = np.zeros_like(full)
    for slot in qc["slots"]:
        col = int(slot["slot"][1:]) - 1
        p = people[slot["participant"]]
        rate = (slot["end"]["frame"] - slot["start"]["frame"]) / np.diff(p["markers_s"])[0]
        t = (ends - slot["start"]["frame"]) / rate + p["markers_s"][0] - prog["content_start_s"]
        lo, hi = t - BACK / rate, t - END_GAP / rate
        a, b = intervals([(a, b) for a, b, _ in p["segments_s"]])
        touched[:, col] = np.searchsorted(a, hi, side="left") > np.searchsorted(b, lo, side="right")
        a, b = intervals([(a, b) for a, b, lexical in p["segments_s"] if lexical])
        if len(a):
            k = np.searchsorted(a, lo, side="right") - 1
            full[:, col] = (k >= 0) & (hi <= b[k]) & (lo >= 0) & (hi <= prog["content_len_s"])
    return full, np.all(full == touched, axis=1)


def evaluate(ep, prog):
    frames, scores = [], []
    files = sorted((ep / "features").glob("uma16-*.h5"))
    assert len(files) == 10
    for file in files:
        with h5py.File(file) as h:
            x = h["X"]
            assert h.attrs["version"] == "recover16-spatial10-v2"
            feat = json.loads(x.attrs["features"]).index("srp_phat_score")
            names = list(json.loads(x.attrs["subsets_1based"]))
            scores.append(x[:, :, :, feat][:, :, [names.index(k) for k in SUBSETS]])
            frames.append(h["capture_frame"][:])
    ends, score = np.concatenate(frames), np.concatenate(scores)
    assert np.all(np.diff(ends) > 0)
    ref, stable = reference(ends, prog, read_json(ep / "qc.json"))
    rows, pairs = [], []
    for n in [1, 2]:
        mask = stable & (ref.sum(1) == n)
        target = ref[mask]
        for k, name in enumerate(SUBSETS):
            s = score[mask, :, k]
            valid = np.isfinite(s).all(1)
            order = np.argsort(-np.where(np.isfinite(s), s, -np.inf), axis=1, kind="stable")
            hits = np.take_along_axis(target, order[:, :n], 1)
            rows.append(dict(episode=ep.name, speakers=n, subset=name, ticks=len(s),
                             scored=int(valid.sum()), first_active=int((valid & hits[:, 0]).sum()),
                             exact=int((valid & hits.all(1)).sum()),
                             boundary_ties=int((valid & (np.take_along_axis(s, order[:, n-1:n], 1)[:, 0]
                                                      == np.take_along_axis(s, order[:, n:n+1], 1)[:, 0])).sum())))
            if n == 2:
                i, j = np.where(target)[1].reshape(-1, 2).T
                sep = np.minimum(j-i, 10-(j-i))
                predicted_gap = np.abs(order[:, 0] - order[:, 1])
                failed_second = valid & hits[:, 0] & ~hits[:, 1]
                for d in range(1, 6):
                    keep = sep == d
                    pairs.append(dict(episode=ep.name, subset=name, nominal_separation_deg=36*d,
                                      ticks=int(keep.sum()), exact=int((keep & valid & hits.all(1)).sum()),
                                      second_wrong_given_first_correct=int((keep & failed_second).sum()),
                                      wrong_second_next_to_first=int((keep & failed_second
                                                                    & np.isin(predicted_gap, [1, 9])).sum())))
    return rows, pairs, [ends[stable & (ref.sum(1) == 1) & ref[:, k]] for k in range(10)]


def raw_pair(ep, by_slot, az0):
    waves = []
    for mic in [2, 9]:
        fs, w = wavfile.read(ep / "unzipped_16channel" / f"A1-mic-{mic:02}.wav", mmap=True)
        assert fs == FS and w.ndim == 1
        waves.append(w)
    assert len(waves[0]) == len(waves[1])
    freq = np.fft.rfftfreq(FFT, 1 / FS)
    band = (freq >= 300) & (freq <= 3200)
    pos = np.array([[.063, -.063], [-.063, .063]])
    lag_max = np.linalg.norm(pos[0] - pos[1]) / 343
    # Include the continuous physical endpoints.
    lag = np.unique(np.r_[-lag_max, np.arange(-33, 34) / (4 * FS), lag_max])
    lag = lag[np.abs(lag) <= lag_max]
    steering = np.exp(2j * np.pi * freq[band, None] * lag)
    idx = np.arange(FFT)[None, :] + np.arange(CONTEXT)[:, None] * HOP
    hann = np.hanning(FFT)
    rows = []
    for k, times in enumerate(by_slot):
        if not len(times):
            continue
        az = np.deg2rad(az0 - 36 * k)
        dist = np.linalg.norm(.30 * np.array([np.cos(az), np.sin(az)]) - pos, axis=1)
        theory = (dist[0] - dist[1]) / 343
        for i in np.linspace(0, len(times)-1, min(len(times), 64), dtype=int):
            end = times[i]
            spectra = [np.fft.rfft(w[end-BACK+idx].astype(float) * hann, axis=1)[:, band] for w in waves]
            cross = np.sum(spectra[0] * spectra[1].conj(), axis=0)
            if not np.any(np.abs(cross)):
                raise ValueError(f"Silent raw window at {end}")
            power = np.real((cross / np.maximum(np.abs(cross), 1e-30)) @ steering)
            rows.append(dict(slot=f"S{k+1:02}", capture_frame=int(end),
                             observed_us=lag[np.argmax(power)] * 1e6, nominal_us=theory * 1e6))
    return rows


def check_full_array(ep, prog):
    """Independently recompute full-array PHAT scores on uniformly spaced overlap ticks."""
    cfg = read_json(ep / "qc.json")
    waves = [wavfile.read(ep / "unzipped_16channel" / f"A1-mic-{i:02}.wav", mmap=True)
             for i in range(1, 17)]
    assert all(fs == FS and w.ndim == 1 and len(w) == len(waves[0][1]) for fs, w in waves)
    pos = .021 * np.array([[1,-3],[3,-3],[1,-1],[3,-1],[1,1],[3,1],[1,3],[3,3],
                           [-3,3],[-1,3],[-3,1],[-1,1],[-3,-1],[-1,-1],[-3,-3],[-1,-3]])
    ii, jj = np.triu_indices(16, 1)
    f = np.fft.rfftfreq(FFT, 1/FS)
    band = (f >= 300) & (f <= 3200)
    idx = np.arange(CONTEXT)[:,None]*HOP + np.arange(FFT)
    rows = []
    for path in sorted((ep / "features").glob("uma16-*.h5")):
        with h5py.File(path) as h:
            x, ends = h["X"], h["capture_frame"][:]
            ref, stable = reference(ends, prog, cfg)
            keep = np.flatnonzero(stable & (ref.sum(1)==2) & h["energy_valid"][:])
            az = np.deg2rad(json.loads(x.attrs["slot_az_uma_deg"]))
            d = np.linalg.norm(.30*np.c_[np.cos(az), np.sin(az)][:,None] - pos, axis=-1)
            phase = np.exp(2j*np.pi*f[band,None]*(d[:,None,ii]-d[:,None,jj])/343)
            k = list(json.loads(x.attrs["subsets_1based"])).index("FULL16")
            q = json.loads(x.attrs["features"]).index("srp_phat_score")
            for z in np.linspace(0,len(keep)-1,min(8,len(keep)),dtype=int):
                t = keep[z]
                end = ends[t]
                y = np.stack([w[end-BACK+idx] for _,w in waves],axis=-1).astype(float)
                spec = np.fft.rfft(y*np.hanning(FFT)[None,:,None],axis=1)[:,band]
                cross = (spec[:,:,ii]*spec[:,:,jj].conj()).sum(axis=0)
                raw_score = (phase*(cross/np.maximum(np.abs(cross),1e-30))).real.mean(axis=(1,2))
                archived = x[t,:,k,q].astype(float)
                rows.append(dict(capture_frame=int(end), max_abs_score_diff=max(abs(raw_score-archived)),
                                 ordered_top2_match=int(np.array_equal(np.argsort(-raw_score, kind="stable")[:2],
                                                                      np.argsort(-archived, kind="stable")[:2]))))
    return rows


def plot_spacing(rows, out):
    fig, ax = plt.subplots(figsize=(8.2,4), layout="constrained")
    for k, s in enumerate(SUBSETS):
        vals, labels = [], []
        for d in range(36,181,36):
            rr = [r for r in rows if r["subset"]==s and r["nominal_separation_deg"]==d]
            n = sum(r["ticks"] for r in rr)
            vals.append(100*sum(r["exact"] for r in rr)/n)
            labels.append(f"{d}°\n{n:,} ticks")
        ax.plot(range(5),vals,marker=["s","D","^","o"][k], color=COLORS[k], label=s)
    ax.set(xticks=range(5), xticklabels=labels, ylim=(-3,103), ylabel="Both active seats in top 2 (%)",
           xlabel="Nominal angular separation of the two annotated seats", title="N01     Which second seat does the array recover?")
    ax.grid(axis="y",alpha=.2)
    ax.legend(ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.22))
    save(fig,out,"overlap-spacing")


def save(fig, out, stem):
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{stem}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot(raw, runs, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    slots = sorted({r["slot"] for r in raw})
    obs = [[r["observed_us"] for r in raw if r["slot"] == s] for s in slots]
    theory = [next(r["nominal_us"] for r in raw if r["slot"] == s) for s in slots]
    low, med, high = np.percentile(obs, [10, 50, 90], axis=1)
    fig, ax = plt.subplots(figsize=(8.6, 3.7), layout="constrained")
    x = np.arange(len(slots))
    ax.axhline(0, color=".8", lw=1)
    ax.errorbar(x-.08, med, yerr=[med-low, high-med], fmt="o", capsize=4, color="#185569",
                label="Measured median and 10th–90th percentile")
    ax.scatter(x+.08, theory, marker="x", s=54, color="#bd5227", label="Nominal geometry")
    ax.set(xticks=x, xticklabels=slots, xlabel="Playback seat (one annotated talker)",
           ylabel="Arrival time at mic 2 minus mic 9 (µs)", title="N01 / A1     Direction cues in two raw microphone channels")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.24), ncol=2, frameon=False)
    save(fig, out, "raw-delay")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8), sharey=True, layout="constrained")
    for ax, (n, metric, title) in zip(axes, [(1,"exact","One talker\nFind its seat"),
                                              (2,"first_active","Two talkers\nFind either seat at rank 1"),
                                              (2,"exact","Two talkers\nFind both seats in top 2")]):
        for ep in sorted({r["episode"] for r in runs}):
            values = [next(100*r[metric]/r["ticks"] for r in runs
                           if r["episode"] == ep and r["speakers"] == n and r["subset"] == s) for s in SUBSETS]
            ax.plot(range(4), values, color=".68", linewidth=1, alpha=.75)
        for k, s in enumerate(SUBSETS):
            rr = [r for r in runs if r["subset"] == s and r["speakers"] == n]
            val = 100 * sum(r[metric] for r in rr) / sum(r["ticks"] for r in rr)
            ax.scatter(k, val, color=COLORS[k], s=43, zorder=3)
            ax.annotate(f"{val:.1f}", (k,val), xytext=(0,8), textcoords="offset points", ha="center", size=9)
        ax.set(xticks=range(4), xticklabels=["Inner\n4","Corner\n4","Spread\n8","Full\n16"], title=title,
               ylim=(0,106), xlim=(-.35,3.35))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Correct windows (%)")
    fig.suptitle("N01     Seat retrieval with SRP-PHAT  /  eight replays of the same meeting")
    save(fig, out, "seat-retrieval")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = read_json(args.night / "plan.json")
    assert plan["night"] == 1 and plan["rule"] == "none" and plan["A"] == plan["B"]
    prog = read_json(args.night.parent / "programs" / plan["source"] / "program.json")
    az0 = read_json(args.night.parents[1] / "nights.json")["s01_uma_az_deg"] - plan["uma_rotation_deg"]
    rows, pairs = [], []
    for label in ["A1","A2","A3","A4","B1","B2","B3","B4"]:
        ep = args.night / "episodes" / label
        rr, pp, by_slot = evaluate(ep, prog)
        rows.extend(rr)
        pairs.extend(pp)
        if label == "A1":
            raw = raw_pair(ep, by_slot, az0)
            checked = check_full_array(ep, prog)
    write_csv(args.out / "raw-delay.csv", raw)
    write_csv(args.out / "seat-retrieval.csv", rows)
    write_csv(args.out / "overlap-spacing.csv", pairs)
    write_csv(args.out / "raw-score-check.csv", checked)
    plot(raw, rows, args.out)
    plot_spacing(pairs, args.out)
