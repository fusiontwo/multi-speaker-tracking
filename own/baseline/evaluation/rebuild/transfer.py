"""Aggregate actual transfer errors with the specified corpus and sampling units."""

import argparse
import json
from pathlib import Path
from meeteval.wer.wer.cp import cp_word_error_rate
from evaluation.rebuild.mandarin import characters
from evaluation.metrics import diarization
from evaluation.rebuild.score import interval_ratio, score_activity


def mandarin_excerpts(cohort, predictions):
    rows = {}
    for path in sorted(predictions.glob("*.json")):
        row = json.loads(path.read_text())
        cp = cp_word_error_rate(
            characters(json.loads((cohort / path.name).read_text())["reference"]),
            characters(row["result"]["segments"]),
            reference_sort=False,
            hypothesis_sort=False,
        )
        rows[path.stem] = dict(
            errors=cp.errors, den=cp.length, seconds=row["result"]["seconds"]
        )
    assert len(rows) == 20
    return dict(rows=rows, cpCER=interval_ratio(list(rows.values()), "errors", "den"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("chime", "aishell", "short", "results", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--full",
        type=Path,
        help="Full-session reference directory for array interventions",
    )
    a = p.parse_args()
    out = {}
    for name, root, folder in [
        ("chime", a.chime, "transfer_nemotron"),
        ("aishell", a.aishell, "transfer_nemotron"),
        ("nemotron_60", a.short, "nemotron_60"),
    ]:
        rows = {}
        for path in sorted(root.glob("*.json")):
            pred = json.loads((a.results / folder / path.name).read_text())
            ref = json.loads(path.read_text())
            d = diarization(ref["reference"], pred["segments"], ref["uem"])
            rows[path.stem] = dict(
                errors=sum(
                    d[k]
                    for k in (
                        "miss_seconds",
                        "false_alarm_seconds",
                        "confusion_seconds",
                    )
                ),
                den=d["reference_speaker_seconds"],
                DER=d["DER"],
                seconds=pred["inference_seconds"],
                duration=ref["duration"],
            )
        if name == "chime":
            devices = {}
            for mic in sorted({s.rsplit("_", 1)[0] for s in rows}):
                group = [d for s, d in rows.items() if s.startswith(mic + "_")]
                devices[mic] = sum(d["errors"] for d in group) / sum(
                    d["den"] for d in group
                )
            out[name] = dict(session="S02", rows=rows, DER_by_first_mic=devices)
        else:
            out[name] = dict(
                rows=rows, DER=interval_ratio(list(rows.values()), "errors", "den")
            )
    out["aishell_moss"] = mandarin_excerpts(a.aishell, a.results / "aishell_moss")
    if a.full is not None:
        groups = {}
        for label in ("offline", "mean", "steered"):
            grp = {}
            for path in sorted((a.results / ("nemotron_" + label)).glob("MTG*.json")):
                ref = json.loads((a.full / path.name).read_text())
                grp[path.stem] = score_activity(ref, json.loads(path.read_text()))
            groups[label] = grp
        if all(len(g) == 36 for g in groups.values()):
            contrasts = {}
            for lo, hi in [
                ("offline", "mean"),
                ("offline", "steered"),
                ("mean", "steered"),
            ]:
                rows = []
                for sid, prev in groups[lo].items():
                    nxt = groups[hi][sid]
                    r = {
                        "delta": nxt["all_errors"] - prev["all_errors"],
                        "den": prev["all_ref"],
                    }
                    rows.append(r)
                contrasts[hi + "_minus_" + lo] = interval_ratio(
                    rows, "delta", "den"
                ) | {"lower_error_sessions": sum(r["delta"] < 0 for r in rows)}
            out["nemotron_array"] = dict(sessions=groups, contrasts=contrasts)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
