"""Independent integer DER checks using bit masks, clock inversion and dynamic programming."""

from pathlib import Path
import json, csv, os
import numpy as np

assert os.getpriority(os.PRIO_PROCESS, 0) == 19
OUT = Path("results/raw")


def rebuild():
    path = Path("../../../uma16-data-gen/data")
    qc = json.loads((path / "N01_2026-11-25/episodes/A1/qc.json").read_text())
    prog = json.loads((path / "programs/Bmr031/program.json").read_text())
    t = np.arange(80, qc["capture_frames"], 160)
    ref = np.zeros((len(t), 9), bool)
    inside = np.ones(len(t), bool)
    for slot in qc["slots"]:
        person = next(s for s in prog["participants"] if s["id"] == slot["participant"])
        a, b = person["markers_s"]
        i, j = slot["start"]["frame"], slot["end"]["frame"]
        times = (t - i) * (b - a) / (j - i) + a - prog["content_start_s"]
        inside &= (times >= 0) & (times < prog["content_len_s"])
        left, right, _ = np.asarray(person["segments_s"]).T
        ref[:, int(slot["slot"][1:]) - 1] = np.searchsorted(
            np.sort(left), times, "right"
        ) > np.searchsorted(np.sort(right), times, "right")
    return inside, ref


def score(y, h):
    inter = np.array(
        [[np.count_nonzero(y[:, i] & h[:, j]) for i in range(9)] for j in range(8)]
    )
    lookup = {0: (0, ())}
    for row in inter:
        frontier = {}
        for bits, (value, mapping) in lookup.items():
            for i, v in enumerate(row):
                if bits & (1 << i):
                    continue
                tag = bits | (1 << i)
                frontier[tag] = max(
                    frontier.get(tag, (-1, ())), (value + int(v), mapping + (i,))
                )
        lookup = frontier
    correct, mapping = max(lookup.values())
    a = y.sum(1)
    b = h.sum(1)
    errors = int(np.maximum(a, b).sum()) - correct
    miss = int((a - b)[a > b].sum())
    false = int((b - a)[b > a].sum())
    return dict(
        frames=len(y),
        ref=int(a.sum()),
        pred=int(b.sum()),
        hit=correct,
        miss=miss,
        fa=false,
        conf=errors - miss - false,
        err=errors,
        DER=errors / int(a.sum()),
        mapping=list(mapping),
    )


def run():
    keep, y = rebuild()
    data = np.load(OUT / "evidence_N01.npz")
    result = {}
    for key in ["nemotron", "m5_13", "full", "attention", "m6_13"]:
        bits = data["prediction_" + key].ravel()
        h = (bits[: len(keep), None] & (128 >> np.arange(8))) != 0
        if key == "nemotron":
            original = np.load(OUT / "nemo_N01_0.32.npz")["p"]
            np.testing.assert_array_equal(h, original[: len(keep)] >= 0.5)
        result[key] = score(y[keep], h[keep])
    # Compare only after the independent pass.
    with open("results/aggregated/N01_paired.csv") as f:
        reference = {r["model"]: r for r in csv.DictReader(f)}
    for key, row in result.items():
        row["differences"] = {
            k: v - int(reference[key][k])
            for k, v in row.items()
            if isinstance(v, int) and int(reference[key][k]) != v
        }
    print(result, flush=True)
    (OUT / "nemo_independent.json").write_text(json.dumps(result, indent=2) + "\n")
    assert not any(v["differences"] for v in result.values())
    item = np.load(OUT / "nemo_mics.npz")
    y = y[6000:6816]
    raw = item["p"] >= 0.5
    assert raw.shape == (8, 816, 8)
    checks = {str(name): score(y, h) for name, h in zip(item["mics"], raw)}
    for name, h in zip(item["mics"], raw):
        checks[str(name)]["count_change_vs_mic1"] = int(
            (h.sum(1) != raw[0].sum(1)).sum()
        )
    print(checks)
    (OUT / "nemo_mics_score.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    run()
