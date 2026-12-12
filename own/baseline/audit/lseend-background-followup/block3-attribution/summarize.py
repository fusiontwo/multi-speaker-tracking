"""Summarize completed paired CPU evidence and check that the comparisons share their inputs."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
MEETINGS=("IB4001","IB4002")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def summary(run):
    modes={mode:json.loads((run/f"{mode}.json").read_text()) for mode in ("A","B","alternate")}
    base=modes["A"]
    keys=("source_sha256","checkpoint_sha256")
    for mode,r in modes.items():
        assert all(base["environment"][k]==r["environment"][k] for k in keys)
        assert r["registration_sha256"]==sha(HERE/"PROTOCOL.md") and r["limits"]["quota"]==1.0
        assert r["limits"]["memory_cap"]==4*2**30
        for uid in MEETINGS:
            ref=base["records"][uid]
            rec=r["records"][uid]
            assert ref["block3"]["input_sha256"]==rec["block3"]["input_sha256"]
            assert ref["decoder"]["feature_sha256"]==rec["decoder"]["feature_sha256"]
            assert rec["decoder"]["archived_interior"]["decision_changes"]==0
            if mode!="alternate":
                assert rec["capture"]["official_encoder"]==ref["capture"]["official_encoder"]
                assert rec["decoder"]["original_labels"]["exact"] and rec["decoder"]["time_reversed_labels"]["exact"]
    cases=[base["records"][uid] for uid in MEETINGS]
    def pair(vals):
        return dict(zip((*MEETINGS,"gap"),(*vals, vals[0]-vals[1])))
    stages={"block2":pair([r["capture"]["official_encoder"]["b2"]["adjusted"] for r in cases])}
    for name in cases[0]["block3"]["sublayers"]:
        stages[name]=pair([r["block3"]["sublayers"][name]["score"]["adjusted"] for r in cases])
    baseline={key:pair([r["block3"][f"frozen_input_{key}"]["adjusted"] for r in cases]) for key in ("b3","b4")}
    arms={}
    for name in cases[0]["block3"]["arms"]:
        rows=[r["block3"]["arms"][name] for r in cases]
        arm={}
        for key in ("b3","b4"):
            arm[key]=pair([r[key]["adjusted"] for r in rows])
            arm[key]["gap_change"]=arm[key]["gap"]-baseline[key]["gap"]
            arm[key]["max_abs_valid_change"]={uid:r[key+"_change"]["max_abs"] for uid,r in zip(MEETINGS,rows)}
        arm["first_chunk_max_abs"]={uid:r["first_chunk_change"]["max_abs"] for uid,r in zip(MEETINGS,rows)}
        arms[name]=arm
    runtime={}
    for mode,r in modes.items():
        runtime[mode]={}
        for uid,record in r["records"].items():
            b=record["block3"]
            runtime[mode][uid]=dict(block3=b["isolated_b3_vs_A"],block4=b["propagated_b4_vs_A"],
                adjusted_b3_delta=b["frozen_input_b3"]["adjusted"]-baseline["b3"][uid],
                adjusted_b4_delta=b["frozen_input_b4"]["adjusted"]-baseline["b4"][uid],
                short_logits=record["decoder"]["vs_pinned_A"])
    data=dict(registered_sha256=sha(HERE/"PROTOCOL.md"), evidence_sha256={m:sha(run/f"{m}.json") for m in modes},
              sublayers=stages,baseline=baseline,interventions=arms,runtime=runtime,
              short_decoder_slot_controls={uid:base["records"][uid]["decoder"]["zero_decoder_slot_positions"]
                                          for uid in MEETINGS},
              max_cgroup_peak_bytes=max(v["limits"]["memory_peak"] for v in modes.values()))
    with (run/"summary.json").open("x") as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write("\n")

if __name__=="__main__":
    summary(Path(sys.argv[1]))
