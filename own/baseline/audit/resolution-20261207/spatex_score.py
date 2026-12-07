"""Aggregate individually bound counterfactual lags without changing the paper ledger."""
import json
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent


def summarize(folder):
    groups = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_bytes())
        group = groups.setdefault(row["subset"], {})
        assert len(row["scenes"]) == row["batch"] and row["precision"] == folder.name
        for scene in row["scenes"]:
            assert scene["uid"] not in group
            group[scene["uid"]] = scene
    result = {}
    for subset, scenes in groups.items():
        report = {}
        for mode in ("native","projected"):
            changed = []
            for item in scenes.values():
                one, many = item["b1"], item["batched"]
                assert one["truth"] == many["truth"] and one["uid"] == many["uid"] == item["uid"]
                changed.append(sum(x!=y for x,y in zip(one[mode]["lag"],many[mode]["lag"],strict=True)))
            report[mode] = dict(changed_pairs=sum(changed),changed_scenes=sum(bool(n) for n in changed),
                b1_ditd_us=mean(s["b1"][mode]["ditd_us"] for s in scenes.values()),
                batch_ditd_us=mean(s["batched"][mode]["ditd_us"] for s in scenes.values()),
                waveform_max_abs=max(s["waveform_max_abs_b1_vs_group"][mode] for s in scenes.values()))
        if len(scenes) == 500:
            assert set(scenes) == {f"{i:06}" for i in range(500)}
        result[subset] = dict(scenes=len(scenes), **report)
    n = sum(row["scenes"] for row in result.values())
    return dict(scenes=n, complete=len(result)==7 and n==3500, subsets=result,
        changes={mode:{k:sum(row[mode][k] for row in result.values()) for k in ("changed_pairs","changed_scenes")}
                 for mode in ("native","projected")})


if __name__ == "__main__":
    out = {f.name:summarize(f) for f in sorted((here/"spatex-inverse").iterdir()) if any(f.glob("*.json"))}
    print(json.dumps(out,indent=2))
