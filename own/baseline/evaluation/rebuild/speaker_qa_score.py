"""Measure paired binary content accuracy for correct and deliberately mismatched speaker cues."""

import argparse
import json
from pathlib import Path

from evaluation.rebuild.score import interval_ratio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "predictions", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--question-only", type=Path, help="Matched question-only response directory"
    )
    a = p.parse_args()
    ids = sorted({r["session"] for r in json.loads(a.roster.read_text())})[::5]
    if len(ids) != 16:
        raise ValueError("Incomplete test roster")
    rows = []
    for sid in ids:
        r = json.loads((a.predictions / (sid + ".json")).read_text())
        if r["session"] != sid:
            raise ValueError(sid)
        arms = r["outputs"]
        row = dict(
            session=sid,
            reference=r["reference"],
            one=1,
            duration=r["input_seconds"],
            peak_rss_kib=r["max_rss_kib"],
        )
        if arms["oracle_target"]["speaker"] == arms["other_speaker"]["speaker"]:
            raise ValueError("Speaker cue control failed")
        for arm, h in arms.items():
            row[arm] = int(h["polarity"] == r["reference"])
            row[arm + "_abstain"] = int(h["polarity"] is None)
            row[arm + "_seconds"] = h["seconds"]
        row["change"] = row["oracle_target"] - row["other_speaker"]
        if a.question_only:
            prior = json.loads((a.question_only / (sid + ".json")).read_text())
            if (
                prior["question"] != r["question"]
                or prior["reference"] != r["reference"]
            ):
                raise ValueError(sid)
            row["question_only"] = int(prior["polarity"] == r["reference"])
            row["question_only_abstain"] = int(prior["polarity"] is None)
            row["above_question_only"] = row["oracle_target"] - row["question_only"]
        rows.append(row)
    if sum(r["reference"] == "yes" for r in rows) != 8:
        raise ValueError("Expected eight yes and eight no questions")
    summary = {}
    for k in ("oracle_target", "other_speaker", "change"):
        summary[k] = interval_ratio(rows, k, "one")
    for k in ("oracle_target", "other_speaker"):
        summary[k].update(
            abstentions=sum(r[k + "_abstain"] for r in rows),
            seconds=sum(r[k + "_seconds"] for r in rows),
            rtf=sum(r[k + "_seconds"] for r in rows) / sum(r["duration"] for r in rows),
        )
    summary.update(
        rescued=sum(r["change"] > 0 for r in rows),
        harmed=sum(r["change"] < 0 for r in rows),
        peak_rss_kib=max(r["peak_rss_kib"] for r in rows),
    )
    from scipy.stats import binomtest

    discordant = summary["rescued"] + summary["harmed"]
    summary["paired_exact_p_two_sided"] = (
        binomtest(summary["rescued"], discordant, 0.5).pvalue if discordant else 1.0
    )
    if a.question_only:
        for key in ("question_only", "above_question_only"):
            summary[key] = interval_ratio(rows, key, "one")
        summary["question_only"]["abstentions"] = sum(
            r["question_only_abstain"] for r in rows
        )
    a.output.write_text(
        json.dumps(
            dict(
                rows=rows,
                summary=summary,
                metric="strict leading yes/no versus original target reference; unparseable response counts as incorrect in either arm",
                scope="16 full held-out meetings, 1 question per meeting, gold activity in both arms; this is a subset/control, not the author judge",
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
