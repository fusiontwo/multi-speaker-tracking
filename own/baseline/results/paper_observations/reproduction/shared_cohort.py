"""Score every frozen system on the same annotated portions of 18 real recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
from common import MAN, MET, OLD, OUT, lines, read, save, sha
from derive import csv

ACTIONS = ["spatialnet", "mca", "arraydps", "patse"]
TRACKS = ["mca_track", "beyond"]
NAMES = {
    "raw": "Mic 0",
    "spatialnet": "SpatialNet",
    "mca": "MCA-DCF-DS",
    "arraydps": "ArrayDPS",
    "patse": "PATSE",
    "mca_track": "MCA-DCF-DS",
    "beyond": "Beyond DER",
    "phase": "PhaseCoder",
}
LEDGER = "05_model_complementarity/shared_inference.json"


def merged(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def amount(intervals, a, b):
    return sum(max(0.0, min(hi, b) - max(lo, a)) for lo, hi in intervals)


def shared():
    from experiments.reanalysis.attribution import global_assignment
    from experiments.reanalysis.recovery import references, records

    sessions = {s["session"]: s for s in lines(MAN) if s["dataset"] == "notsofar"}
    turns = csv("05_model_complementarity/matched_turns.csv.gz").query("dataset=='notsofar'")
    files = csv("01_failure_landscape/core_der_by_meeting.csv.gz").set_index(["session", "model"])
    receipt = read(OUT / LEDGER)
    assert len(receipt["rows"]) == 18 and receipt["degrees"] == [0, 180]
    targets, frame_rows, segments, scores = [], [], [], []
    for result in receipt["rows"]:
        case, sid = result["case"], result["session"]
        session = sessions[sid]
        clip = read(OLD / "matched" / f"{case:02}_spatial.json")
        assert clip["session"] == sid and clip["input_pcm_sha256"] == result["pcm_sha256"]
        start = round(clip["start"] * 16000) / 16000
        end = start + clip["duration"]
        assert abs(amount(merged(session["uem"]), start, end) - (end - start)) < 1e-6
        part = turns[turns.case.eq(case)]
        base = part.query("action=='raw'").set_index("utterance_id")
        words = part.pivot(index="utterance_id", columns="action", values="edits")
        p = pd.DataFrame(records(clip, references(session, clip), "patse", result["patse"]))
        words["patse"] = p.dropna(subset=["utterance_id"]).set_index("utterance_id").edits
        assert words.notna().all().all() and words.index.is_unique
        activity = {}
        annotated = session["utterances"]
        voices = sorted({str(u["speaker"]) for u in annotated if u["start"] < end and u["end"] > start})
        labels = {
            v: merged(
                (max(start, u["start"]), min(end, u["end"])) for u in annotated if str(u["speaker"]) == v
            )
            for v in voices
        }
        for v, iv in labels.items():
            for a, b in iv:
                segments.append(dict(case=case, row="Reference", speaker=v, start=a, end=b))
        for model, field in [
            ("MCA / NSD", "mca_track"),
            ("Beyond DER", "beyond"),
            ("Community-1", "community"),
        ]:
            witness = files.loc[(sid, model)]
            path = Path(witness.file)
            assert sha(path) == witness.sha256
            obj = read(path)
            if model == "Community-1":
                predicted = obj["diarization"]["unknown"]
            elif isinstance(obj, dict):
                predicted = obj.get("SC_initialized_NSD", obj.get("segments"))
            else:
                predicted = obj
            mapping, *_ = global_assignment(session, predicted)
            for v in voices:
                slot = mapping.get(v)
                iv = merged(
                    (max(start, t["start"]), min(end, t["end"]))
                    for t in predicted
                    if str(t["speaker"]) == slot
                )
                activity[field, v] = iv
                for a, b in iv:
                    segments.append(dict(case=case, row=field, speaker=v, start=a, end=b))
        phase = pd.DataFrame(result["phase"]).pivot(
            index="start_sample", columns="profile", values="azimuth_bin"
        )
        assert phase.index.tolist() == list(range(0, 64000, 4000))
        emitted = {}
        for profile in ["raw", "peak"]:
            emitted[profile] = merged(
                (start + t / 16000, start + t / 16000 + 0.25)
                for t, idx in phase[profile].items()
                if idx != 37
            )
        edges = sorted({start, end, *[t for iv in labels.values() for pair in iv for t in pair]})
        concurrent = {k: [] for k in ("silence", "single", "overlap")}
        for a, b in zip(edges, edges[1:]):
            count = sum(amount(iv, a, b) > (b - a) / 2 for iv in labels.values())
            key = "silence" if count == 0 else "single" if count == 1 else "overlap"
            concurrent[key].append((a, b))
        for t, bins in phase.iterrows():
            a = start + t / 16000
            frame_rows.append(
                dict(
                    case=case,
                    session=sid,
                    start=a,
                    end=a + 0.25,
                    raw_bin=int(bins.raw),
                    peak_bin=int(bins.peak),
                    **{k: amount(iv, a, a + 0.25) for k, iv in concurrent.items()},
                )
            )
        for uid, row in base.iterrows():
            a, b = max(row.start, start), min(row.end, end)
            v = str(row.ground_truth_speaker)
            assert b > a and abs(amount(labels[v], a, b) - (b - a)) < 1e-6
            targets.append(
                dict(
                    case=case,
                    session=sid,
                    utterance_id=uid,
                    speaker=v,
                    start=a,
                    end=b,
                    words=int(row.words),
                    overlap=amount(concurrent["overlap"], a, b) / (b - a),
                    **{k: int(words.loc[uid, k]) for k in ["raw", *ACTIONS]},
                    **{k: amount(activity[k, v], a, b) / (b - a) for k in [*TRACKS, "community"]},
                    **{f"phase_{k}": amount(iv, a, b) / (b - a) for k, iv in emitted.items()},
                )
            )
        for k in ["raw", *ACTIONS]:
            if k == "patse":
                sc = result["patse"]["score"]
            elif k == "arraydps":
                sc = read(MET / f"independent_audit/arraydps/meetings/case_{case:02}/score.json")["scores"][
                    "oracle"
                ]["score"]
            elif k == "mca":
                sc = read(OLD / "matched" / f"{case:02}_mca.json")["actions"]["mca"]["score"]
            else:
                sc = clip["actions"][k]["score"]
            assert sc["length"] == base.words.sum() and sc["errors"] >= words[k].sum()
            scores.append(
                dict(
                    case=case,
                    session=sid,
                    model=k,
                    errors=sc["errors"],
                    words=sc["length"],
                    unassigned=int(sc["errors"] - words[k].sum()),
                )
            )
    for rows, name in [
        (targets, "shared_turns"),
        (frame_rows, "shared_frames"),
        (segments, "shared_intervals"),
        (scores, "shared_clip_words"),
    ]:
        save(pd.DataFrame(rows), "05_model_complementarity/" + name + ".csv.gz")


if __name__ == "__main__":
    shared()
