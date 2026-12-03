"""Validate prompt and cohort identity, then compare the three text-only runs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / "results"
sys.path.insert(0,str(ROOT/"evaluation"))
from oracle_metrics import score_oracle_metrics
from plot import CURRENT_RESULTS, FIGURE_STEMS, LABELS_30B, FRONTIER_VERIFICATION, render
from score import GROUPS, IDS, KEY, bounds, diagnostics, merged, stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(key, directory, cohort, baseline_hashes, roster):
    raw = [json.loads(line) for line in (directory/"details.jsonl").read_text().splitlines()]
    pred_path = directory/"predictions.csv"
    pred = pd.read_csv(pred_path,keep_default_na=False)
    receipt = json.loads((directory/"receipt.json").read_text())
    assert receipt["predictions_sha256"] == sha(pred_path) and receipt["total"] == len(cohort)
    assert Counter(pred.inference_status)==receipt["counts"]
    assert pred[KEY].equals(cohort[KEY]) and not pred.duplicated(IDS).any()
    assert pd.DataFrame(raw)[IDS].equals(cohort[IDS])
    assert [r["prompt_sha256"] for r in raw] == baseline_hashes
    for r,p in zip(raw,pred.itertuples(),strict=True):
        assert r["response"].strip()==p.predicted_speaker
        assert (p.predicted_speaker in roster[p.meeting_id])==(p.inference_status=="ok")
    if key != "4b-bf16":
        setting=json.loads((directory/"settings.json").read_text())
        assert setting["model"]==key and setting["mode"]=="full"
        assert setting["runner_sha256"]==sha(BASE/"run.py") and setting["config_sha256"]==sha(BASE/"config.json")
        assert setting["inputs"]=={n:sha(ROOT/"manifests/L"/n) for n in ("evaluation.csv","enrollment.csv")}
        assert receipt["details_sha256"]==sha(directory/"details.jsonl")
    cohort[key]=(pred.inference_status!="ok") | (pred.predicted_speaker!=cohort.speaker)
    return dict(n=len(raw),errors=int(cohort[key].sum()),statuses=receipt["counts"],
                counts_predicted=pred.predicted_speaker.value_counts().to_dict(),
                predictions_sha256=receipt["predictions_sha256"])


def main():
    manifests=ROOT/"manifests"
    cohort=merged(write_joined=False)
    roster=pd.read_csv(manifests/"enrollment.csv").groupby("meeting_id").speaker.agg(set).to_dict()
    old=BASE.parent/"results"
    prompt_hashes=[json.loads(line)["prompt_sha256"] for line in (old/"details.jsonl").read_text().splitlines()]
    experiments={"4b-bf16":old,"4b-control":OUT/"4b-control","30b":OUT/"30b"}
    audit={key:load_run(key,path,cohort,prompt_hashes,roster) for key,path in experiments.items()}
    meetings=sorted(cohort.meeting_id.unique())
    rng=np.random.default_rng(20261203)
    draws=rng.multinomial(len(meetings),np.full(len(meetings),1/len(meetings)),10000)
    summaries, comparisons=[],[]
    all_boot, all_sae={},{}
    for group,flag in GROUPS.items():
        selected=cohort[cohort[flag]==1]
        by_meeting=selected.groupby("meeting_id")
        counts=by_meeting.size().reindex(meetings,fill_value=0).to_numpy()
        denominator=draws@counts
        boots, rates={},{}
        for key in experiments:
            errors=by_meeting[key].sum().reindex(meetings,fill_value=0).to_numpy()
            rates[key]=100*errors.sum()/len(selected)
            boots[key]=np.divide(100*(draws@errors),denominator,
                                 out=np.full(len(draws),np.nan),where=denominator>0)
            if group=="All":
                all_sae[key],all_boot[key]=rates[key],boots[key]
            low,high=bounds(boots[key])
            dl,dh=bounds(boots[key]-all_boot[key])
            summaries.append(dict(group=group,model=key,n=len(selected),meetings=len(by_meeting),
                                  errors=errors.sum(),sae=rates[key],low=low,high=high,
                                  delta_pp=rates[key]-all_sae[key],delta_low=dl,delta_high=dh))
        for base,new in [("4b-bf16","30b"),("4b-control","30b"),("4b-bf16","4b-control")]:
            difference=boots[new]-boots[base]
            low,high=bounds(difference)
            dl,dh=bounds(difference-(all_boot[new]-all_boot[base]))
            comparisons.append(dict(group=group,baseline=base,new=new,n=len(selected),
                    sae_difference_pp=rates[new]-rates[base],low=low,high=high,
                    change_in_subset_penalty_pp=(rates[new]-rates[base])-(all_sae[new]-all_sae[base]),
                    penalty_low=dl,penalty_high=dh,errors_corrected=int((selected[base]&~selected[new]).sum()),
                    new_errors=int((~selected[base]&selected[new]).sum())))
    table=pd.DataFrame(summaries)
    table.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"paired_comparisons.csv",index=False)
    metrics=pd.read_csv(ROOT/"evaluation/results/metrics.csv")
    original=metrics[metrics.model=="L"].set_index("group").loc[list(GROUPS)]
    repeated=table[table.model=="4b-bf16"].set_index("group").loc[list(GROUPS)]
    columns=["n","errors","sae","low","high","delta_pp","delta_low","delta_high"]
    assert np.allclose(original[columns],repeated[columns],equal_nan=True)
    published=cohort.drop(columns=list(experiments)).copy()
    pred=pd.read_csv(OUT/"30b/predictions.csv",keep_default_na=False)
    assert pred[KEY].equals(published[KEY])
    for field in ["predicted_speaker","inference_status","inference_time"]:
        published[f"L_{field}"]=pred[field]
    published["L"]=(pred.predicted_speaker!=published.speaker) | (pred.inference_status!="ok")
    assert published.L.equals(cohort["30b"])
    CURRENT_RESULTS.mkdir(parents=True,exist_ok=True)
    published.to_csv(CURRENT_RESULTS/"joined.csv",index=False)
    stats(published,CURRENT_RESULTS)
    diagnostics(published,CURRENT_RESULTS,{"L":experiments["30b"],"S":ROOT/"spatial-only/results","V":ROOT/"acoustic-only/results"})
    score_oracle_metrics(published,CURRENT_RESULTS)
    current=pd.read_csv(CURRENT_RESULTS/"metrics.csv")
    check=current[current.model=="L"].set_index("group").loc[list(GROUPS)]
    new=table[table.model=="30b"].set_index("group").loc[list(GROUPS)]
    assert np.allclose(check[columns],new[columns],equal_nan=True)
    for name in ["metrics.csv","oracle_metrics.csv","oracle_metrics_by_meeting.csv"]:
        before=pd.read_csv(ROOT/"evaluation/results"/name)
        after=pd.read_csv(CURRENT_RESULTS/name)
        pd.testing.assert_frame_equal(before[before.model!="L"].reset_index(drop=True),
                                      after[after.model!="L"].reset_index(drop=True))
    figure_dir = OUT/"regenerated-figures"
    render(CURRENT_RESULTS,figure_dir,LABELS_30B)
    if not FRONTIER_VERIFICATION.exists():
        public = ROOT/"figures"
        public.mkdir(exist_ok=True)
        for figure in figure_dir.iterdir():
            staged = (public/figure.name).with_suffix(".partial")
            shutil.copyfile(figure,staged)
            staged.replace(public/figure.name)
    audit["prompt_hashes_verified_per_model"]=len(prompt_hashes)
    audit["meetings"]=len(meetings)
    audit["bootstrap_draws"]=len(draws)
    graphs=[figure_dir/f"{s}.{ext}" for s in FIGURE_STEMS for ext in ("pdf","svg","png")]
    audit["graph_model"]="Qwen3-30B-A3B-Instruct-2507 Q4_K_M"
    audit["sha256"]={str(p.relative_to(ROOT)):sha(p) for p in [OUT/"summary.csv",OUT/"paired_comparisons.csv",
                    *CURRENT_RESULTS.glob("*.csv"),CURRENT_RESULTS/"cases.json",*graphs]}
    (OUT/"verification.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(table.pivot(index="group",columns="model",values="sae").round(2))


if __name__=="__main__":
    main()
