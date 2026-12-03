"""Join the complete per-record tables to source-based eligibility and the two independent replays."""
from pathlib import Path
import math
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a


def close(first, second):
    return math.isclose(first, second, rel_tol=0, abs_tol=1e-12)


def main():
    a.limits()
    folder = a.LAYERS/"whole"
    original = a.read(folder/"result.json")
    sources = a.labels_and_sources()
    files = {p.stem:p for p in folder.glob("*.json") if p.name!="result.json"}
    assert set(files) == set(original["recordings"]) == set(sources) and len(files)==18
    assert original["registration_sha256"] == a.sha(a.LAYERS/"FULL_SPLIT.md")
    assert original["checkpoint_sha256"] == a.sha(a.CKPT)
    rows = {}
    inputs = {}
    for uid,path in sorted(files.items()):
        item = a.read(path)
        labels, src = sources[uid]
        assert item == original["recordings"][uid] and item["stage_names"] == a.STAGES
        assert src["labels_sha256"] == item["labels_sha256"]
        assert item["decisions_equal_fraction"] >= 0.999
        expected = a.folds(labels,300)[-1]
        inputs[uid] = dict(record_sha256=a.sha(path), **expected,source_labels_sha256=src["labels_sha256"],
                           reported_saved_decision_agreement=item["decisions_equal_fraction"])
        view = item["views"]["whole"]
        rows[uid] = {}
        independent = a.read(a.HERE/f"{uid}.json") if uid in a.SELECT else None
        if independent is not None:
            assert independent["features_sha256"] == item["features_sha256"]
            assert independent["labels_sha256"] == item["labels_sha256"]
            assert independent["script_sha256"] == a.sha(Path(a.__file__))
            for obs in independent["saved_hypotheses"].values():
                assert obs["decisions"] == len(labels)*5 and obs["agreement"] >= 0.999
                assert obs["h5_disagreements"] / obs["decisions"] <= 0.001
                assert a.sha(Path(obs["path"])) == obs["sha256"]
                assert a.sha(Path(obs["h5_path"])) == obs["h5_sha256"]
            assert max(d for stage in independent["absolute_probe_differences"].values()
                       for d in stage.values()) <= 1.e-12
        for stage in ["label_control",*a.STAGES]:
            rec = view[stage] if stage=="label_control" else view["stages"][stage]
            assert all(rec[k]==v for k,v in expected.items()), (uid,stage)
            k = len(expected["eligible_speaker_indices"])
            if k<2:
                assert "adjusted" not in rec
                continue
            balanced = rec["balanced_accuracy"]
            adjusted = (k*balanced-1)/(k-1)
            assert close(adjusted,rec["adjusted"])
            if stage=="label_control":
                assert adjusted==1 and rec["shifted_balanced_accuracy"]==0
            else:
                if independent is not None:
                    replay = independent["scores"][stage]
                    assert close(replay["adjusted"],adjusted), (uid,stage,replay["adjusted"],adjusted)
                    adjusted = replay["adjusted"]
                rows[uid][stage] = adjusted
    decisions = {}
    summary = original["summaries"]["whole"]
    for stage in a.STAGES:
        vals = {uid:v[stage] for uid,v in rows.items() if stage in v}
        peers = {uid:x for uid,x in vals.items() if uid!="IB4002"}
        unselected = {uid:x for uid,x in peers.items() if uid!="IB4001"}
        x,y = vals["IB4001"],vals["IB4002"]
        med, med16 = median(peers.values()),median(unselected.values())
        criterion = x-y >= 0.20 and y<med
        row = summary["stages"][stage]
        assert len(vals)==row["eligible"] and close(x,row["IB4001"]) and close(y,row["IB4002"])
        assert close(med,row["peer_median"]) and criterion==row["criterion"]
        decisions[stage] = dict(IB4001=x,IB4002=y,margin=x-y,eligible_meetings=len(vals),
                                peer_median=med,peer_count=len(peers),criterion=criterion,
                                unselected_only_median=med16,unselected_count=len(unselected),
                                unselected_only_criterion=x-y>=0.20 and y<med16)
    def first(key):
        return next((x for x,y in zip(a.STAGES,a.STAGES[1:]) if decisions[x][key] and decisions[y][key]),None)
    endpoint = first("criterion")
    assert endpoint==summary["first_sustained_stage"]
    a.save(a.HERE/"full-split.json",dict(first_sustained_stage=endpoint,
           first_sustained_excluding_both_preselected=first("unselected_only_criterion"),
           threshold_margin=0.20,consecutive_stages=2,stages=decisions,per_meeting_adjusted=rows,
           eligible_sources=inputs,original_full_split_result_sha256=a.sha(folder/"result.json"),
           registration_sha256=original["registration_sha256"],checkpoint_sha256=original["checkpoint_sha256"],
           script_sha256=a.sha(Path(__file__)),limits=a.limits()))
    print(endpoint,decisions[endpoint],flush=True)


if __name__ == "__main__":
    main()
