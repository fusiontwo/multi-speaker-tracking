"""Score LOCATA target-versus-interferer attenuation on fixed, VAD-defined intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluation.rebuild.score import interval_ratio


def gains(rows):
    gains = {}
    for role in ("target", "competitor"):
        intervals = [r for r in rows if r["role"] == role]
        if not intervals or sum(r["mix"] for r in intervals) <= 0:
            return None
        mixture = sum(r["mix"] for r in intervals)
        gains[role] = {
            arm: 10 * np.log10(sum(r["power"][arm] for r in intervals) / mixture)
            for arm in ("current", "lag4", "initial")
        }
        gains[role]["seconds"] = 0.25 * len(intervals)
    gains["selectivity"] = {
        arm: gains["target"][arm] - gains["competitor"][arm]
        for arm in ("current", "lag4", "initial")
    }
    return gains


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    records = {}
    for f in sorted(a.runs.glob("*.json")):
        r = json.loads(f.read_text())
        rows = r["rows"]
        records[f.stem] = dict(
            all=gains(rows),
            large_initial_change=gains(
                [v for v in rows if v["initial_error_deg"] >= 15]
            ),
            small_initial_change=gains(
                [v for v in rows if v["initial_error_deg"] < 15]
            ),
            subjects=r["meta"]["source_count"],
            seconds=r["seconds"],
            source_duration=r["meta"]["duration"],
            peak_cuda=r.get("peak_cuda_bytes"),
            peak_rss_kib=r["peak_rss_kib"],
        )
    if (
        len(records) != 8
        or sum(k.startswith(("task4_", "task6_")) for k in records) != 6
    ):
        raise ValueError("Expected all eight multi-source recordings")
    results = {}
    for label, keys in [
        ("moving", [k for k in records if k.startswith(("task4_", "task6_"))]),
        ("static", [k for k in records if k.startswith("task2_")]),
    ]:
        result = {}
        for group in ("all", "large_initial_change", "small_initial_change"):
            items = [records[k][group] for k in keys if records[k][group]]
            if not items:
                continue
            summary = {
                q: float(np.mean([x["selectivity"][q] for x in items]))
                for q in ("current", "lag4", "initial")
            }
            for name in ("lag4", "initial"):
                pairs = [
                    dict(
                        change=x["selectivity"]["current"] - x["selectivity"][name],
                        one=1,
                    )
                    for x in items
                ]
                contrast = interval_ratio(pairs, "change", "one")
                if label == "static" or len(items) < 3:
                    contrast["ci95"] = None
                summary["current_minus_" + name] = contrast
            summary.update(
                eligible_recordings=len(items),
                target_conditioned_seconds=sum(x["target"]["seconds"] for x in items),
                competitor_conditioned_seconds=sum(
                    x["competitor"]["seconds"] for x in items
                ),
            )
            result[group] = summary
        results[label] = result
    a.out.write_text(
        json.dumps(
            dict(
                recordings=records,
                summary=results,
                metric="Target-only output/input channel-0 power gain minus competitor-only gain in dB; zero is unprocessed mixture. Two-second nonoverlapping blocks, all complete blocks, 8 kHz, first eight ordered mics.",
                conditions="All cues use optical GT for the named target and registered measured array pose; current at 0.875s within block, four-second delayed (clipped at zero), or initial measured bearing.",
                eligibility="250ms frames with target >=90% and all others <=10%, or target <=10% and at least one other >=90%. Each target is a separate extraction task. No isolated source-image reference or overlap SDR claimed.",
                interval="Paired recording bootstrap for the six moving sessions. Static results descriptive. Repeated talkers and one room limit transfer.",
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
