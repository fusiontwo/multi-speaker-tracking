"""Compare full AISHELL-4 decoding routes and audit independent pilot reruns."""

import argparse
import json
from pathlib import Path

from evaluation.io import digest
from evaluation.rebuild.mandarin import venue_totals
from evaluation.rebuild.score import interval_ratio


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first_score", type=Path)
    p.add_argument("mean_score", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    first = read(a.first_score)["meetings"]
    mean = read(a.mean_score)["meetings"]
    if len(first) != 20 or set(first) != set(mean):
        raise ValueError("Expected the same 20 full test meetings")
    rows = {}
    for sid, left in first.items():
        right = mean[sid]
        if (
            left["characters"] != right["characters"]
            or left["input_seconds"] != right["input_seconds"]
        ):
            raise ValueError(sid)
        rows[sid] = {
            "cp_error_delta": right["errors"] - left["errors"],
            "ordered_error_delta": right["chrono_cer_errors"]
            - left["chrono_cer_errors"],
            "characters": left["characters"],
        }
    summary = {}
    for key in ("cp_error_delta", "ordered_error_delta"):
        rooms = venue_totals(rows, (key, "characters"))
        summary[key] = {
            "meeting_bootstrap": interval_ratio(list(rows.values()), key, "characters"),
            "venue_bootstrap": interval_ratio(list(rooms.values()), key, "characters"),
        }
    repeats = {}
    for name, primary in (
        ("first", "aishell_ch0_matched"),
        ("mean", "aishell_moss_mean"),
    ):
        sid = "L_R003S01C02"
        pred = a.results / primary / (sid + ".json")
        replay = a.results / ("aishell_" + name + "_repeat2") / (sid + ".json")
        x, y = read(pred), read(replay)
        if x["source_sha256"] != y["source_sha256"] or x["channel"] != y["channel"]:
            raise ValueError(f"Input mismatch for {name}")
        repeats[name] = {
            "session": sid,
            "source_sha256": x["source_sha256"],
            "prediction_sha256": digest(pred),
            "repeat_file_sha256": digest(replay),
            "same_generated_token_count": x["generated_tokens"]
            == y["generated_tokens"],
            "same_utf8_transcription": x["text"] == y["text"],
            "same_attributed_segments": x["segments"] == y["segments"],
            "first_seconds": x["seconds"],
            "repeat_seconds": y["seconds"],
        }
    a.output.write_text(
        json.dumps(
            {
                "direction": "Eight-microphone mean official file helper minus first microphone FP32 feature preparation",
                "interpretation": "Channel input and feature-preparation precision both change across these routes.",
                "input_scores_sha256": [digest(a.first_score), digest(a.mean_score)],
                "summary": summary,
                "repeats": repeats,
                "meetings": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
