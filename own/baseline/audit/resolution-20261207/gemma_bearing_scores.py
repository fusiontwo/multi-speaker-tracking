"""Count per-speaker bearing responses to a physical 180-degree rotation on frozen free generations."""
from collections import Counter
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/"recipes/phasecoder_llm_20261202"))
from pllm_common import circ_diff, parse_fields


def compare(rows):
    totals = Counter()
    scenes = {}
    for scene, answers, generations in rows:
        assert scene not in scenes
        ref = [parse_fields(x) for x in answers]
        pred = [parse_fields(x["text"]) for x in generations]
        counts = Counter()
        for speaker in (1, 2):
            key = ("azimuth_degrees", speaker)
            a, b = [r[key] for r in ref]
            parsed = all(key in p for p in pred)
            x, y = [p.get(key) for p in pred]
            if a is None:
                assert b is None
                counts["silent_speakers"] += 1
                counts["silence_correct_both"] += parsed and x is None and y is None
                continue
            assert circ_diff(a,b) == 180
            counts["active_speakers"] += 1
            if not all(isinstance(v,float) for v in (x,y)):
                counts["missing_numeric_pair"] += 1
                continue
            counts["numeric_pairs"] += 1
            counts["exact_180_response"] += circ_diff(x,y) == 180
            counts["same_bearing"] += circ_diff(x,y) == 0
            counts["more_accurate_own_both"] += circ_diff(x,a) < circ_diff(x,b) and circ_diff(y,b) < circ_diff(y,a)
            counts["exact_absolute_both"] += circ_diff(x,a) == circ_diff(y,b) == 0
            counts["rotation_error_degrees_sum"] += abs(180 - circ_diff(x,y))
        totals.update(counts)
        scenes[scene] = dict(counts)
    return dict(recordings=len(scenes), totals=dict(totals), scenes=scenes)


def from_archived(folder):
    rows = [json.loads(p.read_bytes()) for p in sorted(folder.glob("T1-*.json"))]
    return compare((r["id"],r["reference"],r["generated"]) for r in rows)


if __name__ == "__main__":
    base = here.parent/"final-20261206/gemma"
    out = {p.name: from_archived(p) for p in sorted(base.glob("tasks-*")) if len(list(p.glob("T1-*.json"))) == 4}
    (here/"gemma-bearing-scores.json").write_text(json.dumps(out,indent=1)+"\n")
