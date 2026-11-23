"""Decode original azimuth-bin observations with each documented convention, including abstentions."""

import pandas as pd
from common import MET, ratio, save
from derive import csv


def main():
    path = MET / "phasecoder_rsl_test/colab_whole/active_frames.csv.gz"
    d = pd.read_csv(path)
    rows = []
    for name, g in d.groupby("profile"):
        for method, deg in [("signed", -180 + 10 * g.azimuth_bin), ("notebook", g.azimuth_bin * 360 / 37)]:
            z = g.assign(
                found=g.azimuth_bin.ne(37),
                hit=(g.azimuth_bin != 37) & (abs((deg - g.source_azimuth_deg + 180) % 360 - 180) <= 10),
            )
            if method == "notebook":
                assert (z.hit == z.correct_at_10).all()
            rows.append(
                dict(
                    profile=name,
                    decoder=method,
                    correct=z.hit.sum(),
                    emitted=z.found.sum(),
                    **ratio(z, "hit", cluster="recording"),
                )
            )
    save(pd.DataFrame(rows), "tables/phase_azimuth.csv")
    from experiments.mca_rttm_error_audit import NORMALIZE
    from common import MAN, lines

    ss = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    p = csv("06_recoverability/target_probe.csv.gz")
    z = csv("06_recoverability/probe_outcomes.csv")
    attrs = []
    for uid, g in p.groupby("utterance_id"):
        s = g.iloc[0]
        u = next(x for x in ss[s.session]["utterances"] if x["utterance_id"] == uid)
        competing = {
            NORMALIZE(x["text"])
            for x in ss[s.session]["utterances"]
            if x["speaker"] != u["speaker"] and x["end"] > u["start"] and x["start"] < u["end"]
        }
        attrs.append(
            dict(
                utterance_id=uid,
                words=len(s.reference.split()),
                same_words_in_other=s.reference in competing,
            )
        )
    z = z.merge(pd.DataFrame(attrs), on="utterance_id", validate="many_to_one")
    rows = []
    for (action, adequate), g in z.groupby(["action", "adequate"]):
        h = g[(g.words >= 2) & ~g.same_words_in_other]
        rows.append(
            dict(
                action=action,
                adequate=adequate,
                turns=len(h),
                exact=h.exact.sum(),
                groups=h.group.nunique(),
            )
        )
    save(pd.DataFrame(rows), "tables/probe_phrase_sensitivity.csv")


if __name__ == "__main__":
    main()
