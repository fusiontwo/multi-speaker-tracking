"""Compare all completed streaming steps and exported TS3003c posteriors/RTTMs."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def traces(folder):
    with gzip.open(folder/"steps.jsonl.gz","rt") as stream:
        for line in stream:
            yield json.loads(line)


def compare(root):
    directories=[root/arm for arm in ("official","lean")]
    a,b=[json.loads((p/"result.json").read_bytes()) for p in directories]
    for key in ("row","seed","precision","sha256","input","sample_lengths","settings","output_subsampling_factor",
                "feature_lengths","expected_steps","steps"):
        assert a[key]==b[key],key
    assert a["sample_lengths"]==[41120000] and a["row"]["duration"]==2570
    assert a["steps"]==a["expected_steps"]==10709
    stages=("chunk","encoder","cache","posterior")
    changes={key:dict(unequal_steps=0,first_unequal=None) for key in stages}
    history=[{},{}]
    endpoints=[0,0]
    for i,pair in enumerate(zip(*(traces(p) for p in directories),strict=True)):
        for j,row in enumerate(pair):
            assert row["step"]==i and row["posterior"][0]==endpoints[j]
            endpoints[j]=row["posterior"][1]
            assert row["posterior"][2][0][1]==endpoints[j]-row["posterior"][0]>0
            for key in ("spkcache","fifo"):
                length=row["cache"][key][0][1]
                if length>0 and key not in history[j]:
                    history[j][key]=i
            if row["cache"].get("spkcache_compressed") is True:
                history[j].setdefault("first_compression",i)
        for key in stages:
            left,right=(r[key] for r in pair)
            if left!=right:
                item=changes[key]
                item["unequal_steps"]+=1
                if item["first_unequal"] is None:
                    item["first_unequal"]=dict(step=i,official=left,lean=right)
    assert i+1==a["steps"]
    pred=[np.load(p/"posterior.npy",mmap_mode="r",allow_pickle=False) for p in directories]
    for j,(r,x,p) in enumerate(zip((a,b),pred,directories,strict=True)):
        assert x.shape==tuple(r["posterior"][0])==(1,r["feature_lengths"][0],8)
        assert 0<=endpoints[j]-x.shape[1]<24 and r["cuda_initialized"] is False
        assert digest(p/"rttm/TS3003c.rttm")==r["score"]["rttm_sha256"]
        if r["posterior"][1]=="torch.float32":
            assert hashlib.sha256(memoryview(x).cast("B")).hexdigest()==r["posterior"][2]
        assert {"fifo","spkcache"}.issubset(history[j])
    delta=np.abs(pred[0]-pred[1])
    report=dict(recording="TS3003c",duration_s=2570,precision=a["precision"],trace_steps=a["steps"],
                cohort_index_zero_based=2,first_cohort_size=12,frontend_equal=a["features"]==b["features"],
                per_stage=changes,first_nonempty_cache_steps=dict(zip(("official","lean"),history)),
                cumulative_frames_before_native_trim=endpoints,final_posterior_shape=list(pred[0].shape),
                posterior_bitwise_equal=a["posterior"]==b["posterior"],changed_posterior_values=int(np.count_nonzero(delta)),
                max_abs_posterior_difference=float(delta.max()),rttm_byte_equal=(
                    (directories[0]/"rttm/TS3003c.rttm").read_bytes()==(directories[1]/"rttm/TS3003c.rttm").read_bytes()),
                arms={r["arm"]:{k:r[k] for k in ("score","infer_seconds","rtf","rss_peak_bytes","cgroup_peak_bytes",
                                                       "frontend_calls","posterior")} for r in (a,b)},
                arm_evidence={p.name:{f:digest(p/f) for f in ("result.json","audio.jsonl","posterior.npy",
                                  "steps.jsonl.gz","rttm/TS3003c.rttm")} for p in directories})
    (root/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    def yes(value):
        return "yes" if value else "no"
    lines=["# TS3003c whole-meeting CPU result","",
           f"Both {a['precision'].upper()} arms finished all {a['steps']:,} consecutive 0.32 s-latency steps over "
           "2,570 seconds of AMI SDM audio. TS3003c was the third of 12 recordings in the original first OOM cohort.","",
           "| Arm | DER | Miss | False alarm | Confusion | Ref / hyp speakers | SCA | Inference time | RTF | Peak RSS |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in (a,b):
        s=r["score"]
        lines.append(f"| {r['arm']} | {s['DER_percent']:.5f}% | {s['miss_percent']:.5f}% | "
                     f"{s['false_alarm_percent']:.5f}% | {s['confusion_percent']:.5f}% | "
                     f"{s['reference_speakers']} / {s['predicted_speakers']} | {s['SCA_percent']:.0f}% | "
                     f"{r['infer_seconds']:.1f} s | {r['rtf']:.3f} | {r['rss_peak_bytes']/2**30:.2f} GiB |")
    lines.extend(["","| Stage | Unequal steps | First unequal step (zero-based) |","|---|---:|---:|"])
    for key,item in changes.items():
        first=item["first_unequal"]
        lines.append(f"| {key} | {item['unequal_steps']} | {first['step'] if first else 'none'} |")
    lines+=["",f"Whole-frontend equality — {yes(report['frontend_equal'])}. Final posterior byte equality — "
            f"{yes(report['posterior_bitwise_equal'])}. Changed posterior values — {report['changed_posterior_values']:,} "
            f"of {pred[0].size:,}. Maximum absolute difference — {float(delta.max()):.9g}. "
            f"Final RTTM byte equality — {yes(report['rttm_byte_equal'])}.",
            "", "The score uses this meeting's original reference RTTM, zero collar and includes overlapping speech. "
            "SCA is the speaker-count outcome for one recording. The singleton CPU comparison measures the frontend "
            "effect under this dtype and batch composition. Attribution of the historical cu13/cu12 difference remains open.",
            "", "[Official RTTM](official/rttm/TS3003c.rttm) · [Lean RTTM](lean/rttm/TS3003c.rttm) · "
            "[Hashes and numerical comparison](comparison.json)"]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({k:report[k] for k in ("trace_steps","posterior_bitwise_equal","rttm_byte_equal")}))


if __name__=="__main__":
    compare(Path(sys.argv[1]))
