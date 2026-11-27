"""Measure the effect of restoring the EMMA speaker IDs on complete AMI SDM meetings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from dicow_runs import base, cuts, direct_run, predicted_path, reference_path, root, scored_recordings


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


def compare(independent, prefix):
    current = direct_run("ami-sdm", independent)
    previous = root / "outputs" / ("dicow-independent-ami-sdm-diar-native" if independent else "dicow-ami-sdm-diar-ctc-native")
    old, new = collect(previous), collect(current)
    canonical = reference_path("ami/ami-sdm_cutset_test")
    roster = cuts(canonical)
    proof = json.loads((base/"evidence/inputs/dicow-direct-predicted-ids.json").read_bytes())
    estimated = {c["id"]:c for c in cuts(predicted_path("ami-sdm", independent))}
    assert len(roster) == len(old) == len(estimated) == 16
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
        mapping = proof["records"][uid.removeprefix("sdm_")]["new_to_old"]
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
                  source_sha256=sha(canonical), full_direct_estimated_sha256=sha(predicted_path("ami-sdm",independent)),
                  rows=results, totals=totals, delta_counts=delta)
    name = "dicow-direct-sdm-" + ("independent" if independent else "primary") + ("-full" if prefix==16 else f"-prefix-{prefix}")
    dest = base/"evidence/inputs"/(name+".json")
    temp = dest.with_suffix(".pending")
    temp.write_text(json.dumps(record,indent=2)+"\n")
    temp.replace(dest)
    print(name,totals,delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent",action="store_true")
    parser.add_argument("--prefix",type=int,choices=range(1,17),default=16)
    args = parser.parse_args()
    compare(args.independent,args.prefix)
