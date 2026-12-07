"""Count actual long decodes, score changes and exact recurrent token sequences."""
from collections import Counter
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent


def terminal_repeat(tokens):
    """Longest periodic suffix with two or more full periods; ties prefer the shorter period."""
    best = dict(start=len(tokens), period=0, full_cycles=0)
    for width in range(1, len(tokens)//2 + 1):
        start = len(tokens) - width
        while start and tokens[start-1] == tokens[start+width-1]:
            start -= 1
        cycles = (len(tokens)-start)//width
        if cycles >= 2 and start < best["start"]:
            best = dict(start=start, period=width, full_cycles=cycles)
    return best


def report():
    folder = here/"gemma-decode-1071"
    complete = json.loads((folder/"complete.json").read_bytes())
    rows, scores, matched = [], Counter(), 0
    for path in sorted(folder.glob("*-T*-*.json")):
        row = json.loads(path.read_bytes())
        reference = here.parent/"final-20261206/gemma"/("tasks-dry-1071" if row["condition"]=="dry" else "tasks-1071")
        prior = reference/f"{row['task']}-{row['id']}.json"
        assert hashlib.sha256(prior.read_bytes()).hexdigest()==row["previous_sha256"]
        old=json.loads(prior.read_bytes())
        for i,(short,long,check) in enumerate(zip(old["generated"],row["generated"],row["prefix_checks"],strict=True)):
            matched+=check["published_prefix_matches_legacy_text"]
            if short["ended"]:
                continue
            rows.append(dict(scene=row["id"],task=row["task"],input=row["condition"],rotation=i,
                             tokens=len(long["ids"]),ended=long["ended"],repeat=terminal_repeat(long["ids"])))
        scores["compared_pairs"]+=1
        scores["changed_strict_pair_outcome"]+=int(row["prior_score"]["strictly_prefers_own_on_both"] !=
                                                 row["paper_length_score"]["strictly_prefers_own_on_both"])
        scores["changed_field_completeness"]+=int(row["prior_score"]["all_required_fields"] !=
                                                 row["paper_length_score"]["all_required_fields"])
    assert len(rows)==complete["dev_responses"]-complete["ended_by_160"]
    assert scores["compared_pairs"]==complete["replayed_pairs"]
    result=dict(**complete, legacy_prefixes_matching=matched, **scores, previously_censored=rows)
    (here/"gemma-decode-scores.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    report()
