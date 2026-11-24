"""Score paired CHiME-6 room excerpts and summarize headset/array lag diagnostics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from evaluation.rebuild.score import score_activity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cohort", "predictions", "clocks", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    clocks = json.loads(a.clocks.read_text())
    result = {}
    groups = defaultdict(list)
    for path in sorted(a.cohort.glob("*.json")):
        ref = json.loads(path.read_text())
        pred = json.loads((a.predictions / path.name).read_text())
        score = score_activity(ref, pred)
        sid, device, room = ref["session"], ref["device"].split(".")[0], ref["location"]
        groups[(sid, room)].append(score)
        result[path.stem] = dict(
            session=sid, device=device, room=room, start=ref["start"], score=score
        )
    rooms = {}
    diagnostics = {}
    for (sid, room), rows in groups.items():
        der = [r["all_errors"] / r["all_ref"] for r in rows]
        rooms[sid + "_" + room] = dict(
            devices=len(rows), lowest=min(der), highest=max(der), mean=np.mean(der)
        )
    for sid, rx in clocks.items():
        all_pairs = rx["gcc"]
        good = [x for x in all_pairs if x["peak_to_median"] >= 5]
        by = defaultdict(list)
        for x in good:
            by[x["array"], x["room"], x["speaker"]].append(x)
        drift = []
        for seq in by.values():
            seq.sort(key=lambda x: x["start"])
            if seq[-1]["start"] - seq[0]["start"] >= 300:
                drift.append(abs(seq[-1]["lag_samples"] - seq[0]["lag_samples"]) / 16)
        headers = rx["headers"]
        units = defaultdict(set)
        for k, v in headers.items():
            if k.startswith("U"):
                units[k.split(".")[0]].add(v["frames"])
        diagnostics[sid] = dict(
            same_length_within_each_array=all(len(v) == 1 for v in units.values()),
            devices_sorted=sorted(units),
            anchors=rx["anchors"],
            all_pairs=len(all_pairs),
            accepted_pairs=len(good),
            absolute_lag_ms_percentiles=np.quantile(
                [abs(x["lag_samples"]) / 16 for x in good], [0.5, 0.95]
            ).tolist(),
            repeat_groups_5min=len(drift),
            absolute_change_ms_percentiles=np.quantile(drift, [0.5, 0.95]).tolist()
            if drift
            else None,
            quantiles=[0.5, 0.95],
            peak_to_median_threshold=5,
        )
    if len(result) != sum(
        5 * len([k for k in r["headers"] if k.endswith(".CH1")])
        for r in clocks.values()
    ):
        raise ValueError("Missing a device/room prediction")
    a.output.write_text(
        json.dumps(
            dict(windows=result, room_device_spread=rooms, alignment=diagnostics),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
