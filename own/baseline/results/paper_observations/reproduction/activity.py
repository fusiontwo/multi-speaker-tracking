"""Reintegrate original reference and hypothesis interval boundaries for each turn."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from common import COMM, MAN, MET, OLD, lines, read, save, ratio, sha
from experiments.reanalysis.census import mask, intervals, ns


def score(s, pred, model, path, mapping=None):
    ref = intervals(s["utterances"])
    hyp = intervals(pred)
    uem = [(ns(a), ns(b), "use") for a, b in s["uem"]]
    edges = np.unique([v for a, b, _ in ref + hyp + uem for v in (a, b)])
    rs, r = mask(ref, edges)
    hs, h = mask(hyp, edges)
    _, valid = mask(uem, edges)
    dt = np.diff(edges) * valid[:, 0]
    nr = r.sum(axis=1)
    nh = h.sum(axis=1)
    joint = (r * dt[:, None]).T @ h.astype("int64")
    if mapping is None:
        ix, jx = linear_sum_assignment(joint, maximize=True)
        mapping = {rs[i]: hs[j] for i, j in zip(ix, jx) if joint[i, j] > 0}
    total = (dt @ r) / 1e9
    pos = {k: i for i, k in enumerate(rs)}
    group = s["leakage_group"]
    sp = []
    turns = []
    last = {}
    for i, k in enumerate(rs):
        if total[i] <= 0:
            continue
        slot = mapping.get(k)
        correct = joint[i, hs.index(slot)] / 1e9 if slot in hs else 0.0
        sp.append(
            dict(
                dataset=s["dataset"],
                session=s["session"],
                group=group,
                model=model,
                speaker=k,
                slot=slot,
                seconds=total[i],
                correct_seconds=correct,
                recall=correct / total[i],
            )
        )
    for u in sorted(s["utterances"], key=lambda v: (v["start"], v["end"], str(v["speaker"]))):
        k = str(u["speaker"])
        slot = mapping.get(k)
        a, b = edges.searchsorted([ns(u["start"]), ns(u["end"])])
        sl = slice(a, b)
        w = dt[sl]
        dur = int(w.sum())
        if dur <= 0:
            continue
        tracked = h[sl, hs.index(slot)] if slot in hs else np.zeros(len(w), bool)
        coverage = w @ tracked / dur
        anycov = w @ (nh[sl] > 0) / dur
        possible = w @ h[sl] / dur
        available = float(max(possible, default=0))
        deficit = w @ ((~tracked) & (nh[sl] < nr[sl])) / dur
        same = coverage >= 0.5
        if same:
            status = "Mapped activity"
        elif anycov < 0.5:
            status = "Insufficient speech time"
        elif deficit > 0.5 * (1 - coverage):
            status = "Concurrent-slot deficit"
        else:
            status = "Attribution disagreement"
        turns.append(
            dict(
                dataset=s["dataset"],
                session=s["session"],
                group=group,
                model=model,
                utterance_id=u["utterance_id"],
                speaker=k,
                slot=slot,
                start=u["start"],
                end=u["end"],
                duration=dur / 1e9,
                speaker_seconds=total[pos[k]],
                coverage=coverage,
                any_coverage=anycov,
                best_slot=available,
                deficit=deficit,
                peak=int(nr[sl][w > 0].max()),
                overlap=w @ (nr[sl] > 1) / dur,
                gap=np.nan if k not in last else max(0.0, u["start"] - last[k]),
                severe=coverage < 0.05,
                adequate=same,
                stage=status,
                reference_only_timing=available >= 0.5,
                roster_matched=slot is not None,
                source=str(path),
            )
        )
        last[k] = max(last.get(k, 0), u["end"])
    return turns, sp, mapping


def main():
    ss = {(s["dataset"], s["session"]): s for s in lines(MAN)}
    allturn = []
    allsp = []
    source = []

    def add(s, seg, model, p):
        t, sp, m = score(s, seg, model, p)
        allturn.extend(t)
        allsp.extend(sp)
        source.append(
            dict(dataset=s["dataset"], session=s["session"], model=model, file=str(p), sha256=sha(p))
        )
        return m

    for p in sorted(COMM.glob("*_mc_plaza_0/hypotheses.json")):
        sid = p.parent.name.split("_mc_")[0]
        s = ss["notsofar", sid]
        add(s, read(p)["diarization"]["unknown"], "Community-1", p)
        n = MET / "notsofar_challenge_sc_nsd/test" / sid / "mc_plaza_0/profiles.json"
        m = MET / "baseline_qualification/mca_spatial_repair" / sid / "activity.json"
        hist = OLD / "native_activity" / (sid + ".json")
        if m.is_file():
            add(s, read(m), "MCA / NSD", m)
        elif n.is_file():
            add(s, read(n)["SC_initialized_NSD"], "MCA / NSD", n)
        elif hist.exists():
            add(s, read(hist)["segments"], "MCA / NSD", hist)
    t = pd.DataFrame(allturn)
    sp = pd.DataFrame(allsp)
    sp["percentile"] = sp.groupby(["model", "session"]).seconds.transform(
        lambda a: (a.rank(method="average") - 0.5) / len(a)
    )
    t = t.merge(
        sp[["model", "session", "speaker", "percentile"]],
        on=["model", "session", "speaker"],
        validate="many_to_one",
    )
    save(t, "01_failure_landscape/activity_turns.csv.gz")
    save(sp, "02_speaker_coverage/speakers.csv")
    save(pd.DataFrame(source), "00_inventory/diarization_sources.csv")
    matched = t[t.session.isin(t[t.model == "MCA / NSD"].session)].copy()
    assert matched.groupby("utterance_id").size().eq(2).all()
    matched["activity_bin"] = pd.cut(
        matched.percentile, [0, 0.25, 0.5, 0.75, 1], include_lowest=True, labels=["Q1", "Q2", "Q3", "Q4"]
    )
    matched["overlap_bin"] = pd.cut(
        matched.overlap, [-0.001, 0.01, 0.25, 0.75, 1.000001], labels=["0–1%", "1–25%", "25–75%", "75–100%"]
    )
    matched["duration_bin"] = pd.cut(matched.duration, [0, 1, 2, 5, 1e4], labels=["≤1", "1–2", "2–5", ">5"])
    matched["gap_bin"] = np.select(
        [matched.gap.isna(), matched.gap.lt(5), matched.gap.lt(30)],
        ["First", "<5 s", "5–30 s"],
        default="≥30 s",
    )
    matched["miss"] = ~matched.adequate
    matched["id_disagreement"] = matched.stage.eq("Attribution disagreement")
    matched["peak_bin"] = matched.peak.clip(upper=3)
    stats = []
    for dims in [
        ["activity_bin"],
        ["overlap_bin", "activity_bin"],
        ["gap_bin"],
        ["duration_bin"],
        ["peak_bin"],
    ]:
        for key, g in matched.groupby(["model", *dims], observed=True):
            for metric in ["coverage", "miss", "id_disagreement", "severe"]:
                stats.append(
                    dict(
                        model=key[0],
                        factor="+".join(dims),
                        level="/".join(map(str, key[1:])),
                        metric=metric,
                        **ratio(g, metric),
                    )
                )
    save(pd.DataFrame(stats), "02_speaker_coverage/strata.csv")
    # Within the same meeting, duration and overlap band, compare bottom and top speaker quartiles.
    std = []
    for mode, g in matched.groupby("model"):
        cell = (
            g.groupby(["group", "duration_bin", "overlap_bin", "activity_bin"], observed=True)
            .miss.agg(["mean", "size"])
            .unstack("activity_bin")
        )
        z = cell.dropna(subset=[("mean", "Q1"), ("mean", "Q4")])
        mass = z["size"][["Q1", "Q4"]].sum(axis=1)
        pairs = pd.DataFrame(
            dict(
                group=z.index.get_level_values("group"),
                numer=(z["mean"].Q1 - z["mean"].Q4) * mass,
                den=mass,
            )
        )
        std.append(
            dict(
                model=mode,
                contrast="Q1 minus Q4 miss, matched meeting × duration × overlap",
                cells=len(z),
                supported_turns=int(mass.sum()),
                **ratio(pairs, "numer", "den"),
            )
        )
        spg = sp[(sp.model == mode) & sp.session.isin(g.session)].copy()
        for metric in ["micro", "macro"]:
            std.append(
                dict(
                    model=mode,
                    contrast=metric,
                    cells=len(spg),
                    supported_turns=len(g),
                    **(
                        ratio(spg, "correct_seconds", "seconds")
                        if metric == "micro"
                        else ratio(spg, "recall")
                    ),
                )
            )
    save(pd.DataFrame(std), "02_speaker_coverage/controlled.csv")


if __name__ == "__main__":
    main()
