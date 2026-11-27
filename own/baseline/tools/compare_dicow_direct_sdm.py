"""Measure the effect of restoring the EMMA speaker IDs on paired AMI meeting outputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from dicow_runs import aligned_path, base, cuts, direct_run, predicted_path, reference_path, root, scored_recordings


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(folder):
    records = {}
    for attempt, report, cut, row in scored_recordings(folder):
        uid = cut["recording"]["id"]
        assert uid not in records
        hyp = report.parent / "wer" / uid / "tcp_wer_hyp.json"
        result = json.loads(hyp.read_bytes())
        assert all(s["session_id"] == uid for s in result)
        records[uid] = (cut, result, dict(
            attempt=str(attempt), group_report_sha256=sha(report), transcript_sha256=sha(hyp),
            counts={k:int(row["tcp_"+k]) for k in ("errors","length","insertions","deletions","substitutions")}))
    return records


def normalized(segments, mapping):
    return Counter((s["start_time"],s["end_time"],s["words"],mapping[s["speaker"]] if mapping else s["speaker"])
                   for s in segments)


def filtered_words(segments, labels):
    return sum(len(s["words"].split()) for s in segments if s["speaker"] in labels)


def compare(independent, prefix, channel="sdm"):
    suffix = "ami-"+channel
    current = direct_run(suffix, independent)
    previous = root / "outputs" / (f"dicow-independent-{suffix}-diar-native" if independent else f"dicow-{suffix}-diar-ctc-native")
    old, new = collect(previous), collect(current)
    canonical = reference_path("ami/ami-"+("sdm" if channel=="sdm" else "ihm-mix")+"_cutset_test")
    roster = cuts(canonical)
    proof = json.loads((base/"evidence/inputs/dicow-direct-predicted-ids.json").read_bytes())
    direct_manifest = predicted_path(suffix, independent)
    mapped_manifest = aligned_path(suffix, independent)
    estimated = {c["id"]:c for c in cuts(direct_manifest)}
    aligned = {c["id"]:c for c in cuts(mapped_manifest)}
    assert len(roster) == len(estimated) == len(aligned) == 16
    assert prefix <= len(old) <= 16
    required = {cut["recording"]["id"] for cut in roster[:prefix]}
    missing = required - (old.keys() & new.keys())
    if missing:
        raise ValueError(f"Paired decodes still missing for {', '.join(sorted(missing))}")
    if prefix == 16:
        assert len(new) == 16 and (current/"score.json").is_file()
    results = {}
    for ref in roster[:prefix]:
        uid = ref["recording"]["id"]
        old_cut, a, old_run = old[uid]
        new_cut, b, new_run = new[uid]
        assert ref == old_cut == new_cut
        assert ref["recording"] == estimated[ref["id"]]["recording"]
        run_path = Path(new_run["attempt"])
        assert run_path.is_relative_to(current) and not (run_path/"reused-group.json").exists()
        assert new_run["counts"]["length"] == old_run["counts"]["length"]
        mapping = {}
        for newer, older in zip(estimated[ref["id"]]["supervisions"], aligned[ref["id"]]["supervisions"], strict=True):
            assert all(newer[k]==older[k] for k in ("start","duration","recording_id","channel"))
            assert mapping.setdefault(newer["speaker"],older["speaker"]) == older["speaker"]
        if channel == "sdm":
            assert mapping == proof["records"][uid.removeprefix("sdm_")]["new_to_old"]
        else:
            assert estimated[ref["id"]] in cuts(run_path/"diarization.jsonl.gz")
            assert aligned[ref["id"]] in cuts(Path(old_run["attempt"])/"diarization.jsonl.gz")
        assert {s["speaker"] for s in estimated[ref["id"]]["supervisions"]} == mapping.keys()
        unmatched = {s for s,v in mapping.items() if v == "-1"}
        before, after = normalized(a,None), normalized(b,mapping)
        results[uid] = dict(old=old_run, corrected=new_run,
                            target_id_to_old_label=mapping, mapped_timed_segments_removed=sum((before-after).values()),
                            mapped_timed_segments_added=sum((after-before).values()),
                            words_under_formerly_unmatched_targets=[filtered_words(a,{"-1"}),filtered_words(b,unmatched)])
    totals = {mode:{k:sum(r[mode]["counts"][k] for r in results.values()) for k in
              ("errors","length","insertions","deletions","substitutions")} for mode in ("old","corrected")}
    delta = {k:v-totals["old"][k] for k,v in totals["corrected"].items()}
    assert delta["length"] == 0 and delta["errors"] == delta["insertions"]+delta["deletions"]+delta["substitutions"]
    record = dict(coverage=prefix, full_split=16, independent=independent, scope="Within-environment protocol comparison",
                  source_sha256=sha(canonical), full_direct_estimated_sha256=sha(direct_manifest),
                  rows=results, totals=totals, delta_counts=delta)
    name = f"dicow-direct-{channel}-" + ("independent" if independent else "primary") + ("-full" if prefix==16 else f"-prefix-{prefix}")
    dest = base/"evidence/inputs"/(name+".json")
    temp = dest.with_suffix(".pending")
    temp.write_text(json.dumps(record,indent=2)+"\n")
    temp.replace(dest)
    print(name,totals,delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent",action="store_true")
    parser.add_argument("--channel",choices=("sdm","ihm"),default="sdm")
    parser.add_argument("--prefix",type=int,choices=range(1,17),default=16)
    args = parser.parse_args()
    compare(args.independent,args.prefix,args.channel)
