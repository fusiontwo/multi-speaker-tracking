"""Oracle timing capacity while preserving the count of already captured simultaneous reference speakers."""

import numpy as np
import pandas as pd
from common import MAN, lines, read, ratio, save
from experiments.reanalysis.census import intervals, mask, ns
from derive import csv, put


def main():
    src = csv("00_inventory/diarization_sources.csv")
    prior = csv("01_failure_landscape/activity_turns.csv.gz")
    sesh = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    src = src[src.session.isin(src[src.model == "MCA / NSD"].session)]
    rows = []
    for r in src.itertuples():
        s = sesh[r.session]
        pred = read(r.file)
        if isinstance(pred, dict):
            pred = (
                pred["diarization"]["unknown"]
                if r.model == "Community-1"
                else pred.get("SC_initialized_NSD", pred.get("segments"))
            )
        gt = intervals(s["utterances"])
        hp = intervals(pred)
        u = [(ns(a), ns(b), "valid") for a, b in s["uem"]]
        ticks = np.unique([n for a, b, _ in gt + hp + u for n in [a, b]])
        rs, ref = mask(gt, ticks)
        hs, hyp = mask(hp, ticks)
        _, valid = mask(u, ticks)
        dt = np.diff(ticks) * valid[:, 0]
        current = prior[(prior.session == r.session) & (prior.model == r.model)]
        mp = current[["speaker", "slot"]].dropna().drop_duplicates().set_index("speaker").slot.to_dict()
        nh = hyp.sum(axis=1)
        locked = sum((ref[:, rs.index(spk)] & hyp[:, hs.index(k)]).astype(int) for spk, k in mp.items())
        assert np.all(locked <= nh)
        for row in current.itertuples():
            a, b = ticks.searchsorted([ns(row.start), ns(row.end)])
            w = dt[a:b]
            sl = slice(a, b)
            tracked = hyp[sl, hs.index(mp[row.speaker])] if row.speaker in mp else np.zeros(len(w), bool)
            free = nh[sl] > (locked[sl] - tracked)
            frac = w @ free / w.sum()
            assert row.coverage - 1e-9 <= frac <= row.any_coverage + 1e-9
            rows.append(
                dict(
                    session=r.session,
                    group=row.group,
                    model=r.model,
                    utterance_id=row.utterance_id,
                    coverage=row.coverage,
                    available=row.any_coverage,
                    safe=frac,
                    roster=row.roster_matched,
                    peak=row.peak,
                    overlap=row.overlap,
                    status="Already covered"
                    if row.adequate
                    else "Insufficient active time"
                    if row.any_coverage < 0.5
                    else "Occupied by other speakers"
                    if frac < 0.5
                    else "Retiming or reassignment possible",
                )
            )
    d = pd.DataFrame(rows)
    save(d, "06_recoverability/temporal_capacity.csv.gz")
    stats = []
    for mode, g in d.groupby("model"):
        for name, h in [
            ("all misses", g[g.coverage < 0.5]),
            ("severe misses", g[g.coverage < 0.05]),
            ("no roster slot", g[~g.roster]),
            ("existing roster", g[(g.roster) & (g.coverage < 0.5)]),
        ]:
            for status in [
                "Insufficient active time",
                "Occupied by other speakers",
                "Retiming or reassignment possible",
            ]:
                z = h.assign(hit=h.status == status)
                stats.append(
                    dict(model=mode, denominator=name, status=status, count=z.hit.sum(), **ratio(z, "hit"))
                )
    put(stats, "protected_capacity")


if __name__ == "__main__":
    main()
