"""Score the designated estimated speaker consistently across four input conditions."""

import argparse
import json
from pathlib import Path
from evaluation.metrics import diarization, word_errors
from evaluation.rebuild.score import reference_text, tokens, interval_ratio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["manifest", "cohort", "predictions", "runs", "output"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    sessions = {
        v["session"]: v
        for v in map(json.loads, a.manifest.open())
        if v["dataset"] == "notsofar" and v["split"] == "dev"
    }
    rows = {}
    unmapped = []
    for path in sorted(a.runs.glob("*.json")):
        sid = path.stem
        r = json.loads(path.read_text())
        ref = json.loads((a.cohort / path.name).read_text())
        hyp = json.loads((a.predictions / path.name).read_text())
        mapping = diarization(ref["reference"], hyp["segments"], ref["uem"])["mapping"]
        words = reference_text(sessions[sid])
        target = mapping.get(r["speaker"])
        if target not in words:
            unmapped.append(sid)
        text = words.get(target, "")
        arms = {"draft": r["draft"]} | {k: v["text"] for k, v in r["arms"].items()}
        row = {"den": len(text.split()), "target": target}
        row.update({k: word_errors(text, tokens(v))["errors"] for k, v in arms.items()})
        rows[sid] = row
    if not rows:
        raise ValueError("No completed joint comparisons")
    summary = {
        k: interval_ratio(list(rows.values()), k, "den")
        for k in ("draft", "text_correction", "audio_query", "conditioned")
    }
    for name, x, y in [
        ("conditioned_vs_audio", "conditioned", "audio_query"),
        ("correction_vs_draft", "text_correction", "draft"),
    ]:
        pairs = [{"d": r[x] - r[y], "den": r["den"]} for r in rows.values()]
        summary[name] = interval_ratio(pairs, "d", "den")
    a.output.write_text(
        json.dumps(
            dict(sessions=rows, summary=summary, unmatched_or_empty=unmapped), indent=1
        )
    )


if __name__ == "__main__":
    main()
