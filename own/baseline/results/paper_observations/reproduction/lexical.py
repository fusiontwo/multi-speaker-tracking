"""Recompute lexical stages from predicted word streams and estimated activity."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import meeteval
from meeteval.wer.wer.time_constrained import align
from rapidfuzz.distance import Levenshtein
from common import MAN, MET, OLD, lines, read, save, ratio
from activity import score
from experiments.reanalysis import rttm_turns, recovery, attribution
from experiments.mca_rttm_error_audit import NORMALIZE, df_to_seglst


def fixed_words(s, folder, mapping, stage):
    inputs = read(folder / "rttm_asr/protocol.json")
    tag = s["session"] + "_" + inputs["recording"]
    origins = pd.DataFrame(read(s["utterances"][0]["annotation_source"]))
    origins["session_id"] = tag
    ids = {
        (u["speaker"], round(u["start"], 6), round(u["end"], 6), u["text"]): u["utterance_id"]
        for u in s["utterances"]
    }
    ref = df_to_seglst(origins).map(
        lambda v: dict(
            v,
            utterance_id=ids[
                v["speaker"], round(float(v["start_time"]), 6), round(float(v["end_time"]), 6), v["words"]
            ],
            words=NORMALIZE(v["words"]),
        )
    )
    path = folder / "rttm_asr" / stage / "words.jsonl"
    hyp = meeteval.io.SegLST([dict(v, words=NORMALIZE(v["words"])) for v in lines(path)])
    result = {
        v["utterance_id"]: dict(
            utterance_id=v["utterance_id"],
            words=len(v["words"].split()),
            reference=v["words"],
            hypothesis=[],
            I=0,
            S=0,
            D=0,
        )
        for v in ref
    }
    for speaker in sorted(set(v["speaker"] for v in ref)):
        seq = list(
            align(
                ref.filter(lambda x: x["speaker"] == speaker),
                hyp.filter(lambda x: x["speaker"] == mapping.get(speaker)),
                collar=5,
                style="seglst",
            )
        )
        next_uid = None
        future = []
        for a, _ in reversed(seq):
            if a is not None:
                next_uid = a["utterance_id"]
            future.append(next_uid)
        last = None
        for (a, b), nxt in zip(seq, reversed(future)):
            if a is not None:
                last = a["utterance_id"]
            uid = last if a is not None else nxt or last
            if uid is None:
                continue
            v = result[uid]
            if a is None:
                v["I"] += 1
            elif b is None:
                v["D"] += 1
            elif a["words"] != b["words"]:
                v["S"] += 1
            if b is not None:
                v["hypothesis"].append(b["words"])
    for v in result.values():
        v.update(
            stage_word=stage,
            edits=v["I"] + v["D"] + v["S"],
            hypothesis=" ".join(v["hypothesis"]),
            source_words=str(path),
        )
    return pd.DataFrame(result.values())


def main():
    ss = {(s["dataset"], s["session"]): s for s in lines(MAN)}
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        d = Path(tmp)
        for name in ["matched", "utterances.csv.gz", "native_activity"]:
            (d / name).symlink_to(OLD / name)
        rttm_turns.OUT = recovery.OUT = attribution.OUT = d
        rttm_turns.main()
        cost = recovery.ledger()
        attribution.main()
        for name, dest in [
            ("matched_turns.csv.gz", "05_model_complementarity"),
            ("unassigned_insertions.csv", "05_model_complementarity"),
            ("word_diagnostics.csv", "06_recoverability"),
            ("mca_fixed_identity.csv", "06_recoverability"),
            ("mca_rttm_turns.csv.gz", "06_recoverability"),
        ]:
            frame = pd.read_csv(d / name)
            if "source" in frame:
                frame["source"] = frame.source.str.replace(
                    str(d / "matched"), str(OLD / "matched"), regex=False
                )
            save(frame, dest + "/" + name)
        # Correct actual whole-meeting SC/NSD cost for one purchased crop in each unique recording.
        for idx, v in cost[cost.action == "mca"].iterrows():
            m = read(OLD / "matched" / f"{v.case:02}_mca.json")
            cached = (
                m["dataset"] == "notsofar"
                and (
                    MET / "notsofar_challenge_sc_nsd/test" / m["session"] / m["recording"] / "complete.json"
                ).is_file()
            )
            cost.loc[idx, "seconds"] = (
                m["full_meeting_seconds"] + v.asr_seconds + (m["sc_seconds"] if cached else 0)
            )
        save(cost, "07_compute_tradeoff/crop_costs.csv")
    root = MET / "libricss_original_asr_test"
    inputs = {r["utterance_id"]: r for r in lines(root / "inputs.jsonl")}
    raw = {r["utterance_id"]: r for r in lines(root / "predictions.jsonl")}
    asr = []
    for p in sorted((MET / "final_implementation_audit/spatialnet").glob("*.json")):
        for v in read(p)["rows"]:
            a = inputs[v["uid"]]
            ref = a["reference"]
            k = int(np.argmax(v["energy"]))
            assert k == v["slot"] and v["source_sha256"] == a["audio_sha256"]
            hyps = v["hypotheses"]
            h0 = raw[v["uid"]]["hypothesis"]
            asr.append(
                dict(
                    session=a["session"],
                    utterance_id=a["manifest_utterance_id"],
                    words=len(ref),
                    raw=Levenshtein.distance(ref, h0),
                    energy=Levenshtein.distance(ref, hyps[k]),
                    oracle=min(Levenshtein.distance(ref, h) for h in hyps),
                    source=str(p),
                    reference=" ".join(ref),
                    raw_hyp=" ".join(h0),
                    energy_hyp=" ".join(hyps[k]),
                    slot=k,
                )
            )
    a = pd.DataFrame(asr)
    assert len(a) == 4479
    old = pd.read_csv(OLD / "utterances.csv.gz").query("dataset=='libricss'")
    a = a.merge(
        old[["utterance_id", "group", "overlap_ratio", "ground_truth_speaker", "utterance_miss"]],
        on="utterance_id",
        validate="one_to_one",
    )
    a["saved_edits"] = a.raw - a.energy
    a["overlap_bin"] = pd.cut(
        a.overlap_ratio.clip(0, 1), [-0.01, 0, 0.25, 0.75, 1], labels=["None", "0–25%", "25–75%", "75–100%"]
    )
    save(a, "03_spatial_effectiveness/spatialnet_words.csv.gz")
    sp = []
    for name, g in a.groupby("overlap_bin", observed=True):
        sp.append(dict(bin=name, **ratio(g, "saved_edits", "words")))
    save(pd.DataFrame(sp), "03_spatial_effectiveness/spatialnet_overlap.csv")
    outcomes = []
    for sid in read(MET / "paper_qualification/mca/cohort.json")["order"]:
        s = ss["notsofar", sid]
        folder = MET / "baseline_qualification/mca_spatial_repair" / sid
        roster = read(folder / "complete.json")["streams"]
        p = folder / "rttm_asr/estimated.rttm"
        seg = []
        for line in p.read_text().splitlines():
            _, _, _, start, dur, _, _, slot, *_ = line.split()
            seg.append(
                dict(
                    speaker=roster[int(slot)]["speaker"], start=float(start), end=float(start) + float(dur)
                )
            )
        turns, _, mapping = score(s, seg, "MCA / NSD", p)
        base = pd.DataFrame(turns)
        for stage in ["raw", "separated"]:
            word = fixed_words(s, folder, mapping, stage)
            outcomes.append(base.merge(word, on="utterance_id", validate="one_to_one"))
    e = pd.concat(outcomes).query("words>0").copy()
    e["outcome"] = np.where(
        e.adequate, np.where(e.edits == 0, "Correct activity and words", "Mapped, word error"), e.stage
    )
    save(e, "01_failure_landscape/estimated_path_words.csv.gz")
    rows = []
    for (stage, peak), g in pd.concat(
        [e.assign(peak_bin="All"), e.assign(peak_bin=e.peak.clip(upper=3).astype(str))]
    ).groupby(["stage_word", "peak_bin"]):
        for cls in [
            "Insufficient speech time",
            "Concurrent-slot deficit",
            "Attribution disagreement",
            "Mapped, word error",
            "Correct activity and words",
        ]:
            t = g.assign(hit=g.outcome.eq(cls))
            rows.append(
                dict(stage=stage, peak=peak, outcome=cls, count=int(t.hit.sum()), **ratio(t, "hit"))
            )
    save(pd.DataFrame(rows), "01_failure_landscape/landscape.csv")


if __name__ == "__main__":
    main()
