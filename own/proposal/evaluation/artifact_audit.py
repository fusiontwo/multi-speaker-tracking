"""Check every exported result against oracle counts, raw diagnostics and standalone scores."""
import csv
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from score import GROUPS, IDS, M, MODELS, OUT, ROOT

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    gt=pd.read_csv(M/"evaluation.csv")
    enroll=pd.read_csv(M/"enrollment.csv")
    metrics=pd.read_csv(OUT/"metrics.csv")
    assert len(metrics)==len(GROUPS)*len(MODELS)
    ids=list(gt[IDS].itertuples(index=False,name=None))
    checks={"distinct_evaluation_ids":len(set(ids)),"models":{}}
    paths=[OUT/"metrics.csv",OUT/"joined.csv",M/"frozen.sha256"]
    for m,folder in MODELS.items():
        base=ROOT/folder
        env=base/".venv"
        env_cfg=(env/"pyvenv.cfg").read_text()
        assert "include-system-site-packages = false" in env_cfg
        assert (base/"logs/pip-check.txt").read_text().strip()=="No broken requirements found."
        path=base/"results/predictions.csv"
        pred=pd.read_csv(path,keep_default_na=False)
        raw=base/"results/details.jsonl"
        items=[json.loads(line) for line in raw.read_text().splitlines()]
        assert ids==list(pred[IDS].itertuples(index=False,name=None))
        assert ids==[(r["meeting_id"],r["utterance_id"]) for r in items]
        assert len(ids)==len(set(ids))
        profiles=json.loads((base/"results/enrollment.json").read_text())
        for (mid,_),r,row in zip(ids,items,pred.itertuples(index=False)):
            candidates=set(profiles[mid])
            if row.inference_status=="ok": assert row.predicted_speaker in candidates
            if row.inference_status=="inference_error":
                assert "error" in r
            elif m=="S":
                assert 0<=r["doa_deg"]<360 and candidates==r["angular_distance"].keys()
                assert all(0<=v<=180 for v in r["angular_distance"].values())
            elif m=="V":
                assert len(r["embedding"])==192 and np.isfinite(r["embedding"]).all()
                assert candidates==r["cosine_similarity"].keys()
                assert all(-1.00001<=v<=1.00001 for v in r["cosine_similarity"].values())
            else:
                assert isinstance(r["response"],str) and len(r["prompt_sha256"])==64 and isinstance(r["generated_token_ids"],list)
        cli=subprocess.check_output([str(env/"bin/python"),str(base/"scripts/score.py")],text=True)
        (base/"results/metrics.json").write_text(cli)
        solo=json.loads(cli)
        all_row=metrics[(metrics.group=="All")&(metrics.model==m)].iloc[0]
        assert solo["evaluated"]==len(ids) and solo["errors"]==all_row.errors
        assert np.isclose(solo["sae_pct"],all_row.sae)
        smoke=json.loads((base/"results/smoke/receipt.json").read_text())
        assert smoke["config"]==json.loads((base/"configs/model.json").read_text()) and smoke["total"]==2
        receipt=json.loads((base/"results/receipt.json").read_text())
        assert receipt["counts"]==Counter(pred.inference_status)
        checks["models"][m]={"rows":len(pred),"details":len(items),"statuses":receipt["counts"],
                             "standalone_score":solo,"smoke_statuses":smoke["counts"],
                             "environment":str(env),"input_projection":receipt["inputs"]}
        paths.extend([path,raw,base/"results/receipt.json",base/"results/enrollment.json"])
    assert len(set(v["environment"] for v in checks["models"].values()))==3
    extra = pd.read_csv(OUT / "oracle_metrics.csv")
    details = pd.read_csv(OUT / "oracle_metrics_by_meeting.csv")
    assert len(extra) == len(GROUPS) * len(MODELS) * 3
    for row in extra.itertuples(index=False):
        part = details[(details.group == row.group) & (details.model == row.model)]
        sae = metrics[(metrics.group == row.group) & (metrics.model == row.model)].iloc[0]
        assert row.n == part.n.sum() == sae.n
        assert row.meetings == part.meeting_id.nunique() == sae.meetings
        denominator = part.reference_words if row.metric == "cpWER" else part.reference_seconds
        numerator = {"DER":part.der_seconds,"Miss":part.missed_seconds,"cpWER":part.edits}[row.metric]
        assert np.isclose(row.denominator, denominator.sum()) and np.isclose(row.numerator, numerator.sum())
        assert np.isclose(row.rate, 100 * row.numerator / row.denominator)
    paths.extend([OUT / "oracle_metrics.csv", OUT / "oracle_metrics_by_meeting.csv"])
    stems = ["motivation","error_increase","error_overlap","der","miss","cpwer"]
    original_figures=ROOT/"llm-only/comparison-30b/results/original-4b/figures"
    checks["original_figure_directory"]=str(original_figures.relative_to(ROOT))
    for stem in stems:
        for ext in ["pdf","svg","png"]:
            path=original_figures/f"{stem}.{ext}";header=path.read_bytes()[:8]
            if ext=="pdf":assert header.startswith(b"%PDF-")
            elif ext=="svg":assert ET.parse(path).getroot().tag.endswith("svg")
            else:assert header==b"\x89PNG\r\n\x1a\n"
            paths.append(path)
    l=ROOT/MODELS["L"]
    prompt_log=subprocess.check_output([str(l/".venv/bin/python"),str(l/"scripts/verify_prompts.py")],text=True)
    (l/"logs/prompt-audit.log").write_text(prompt_log)
    checks["prompt_audit"]=prompt_log.strip()
    proxy=ROOT/"evaluation/linguistic_proxy"
    paths.extend([proxy/"membership.csv",proxy/"receipt.json",proxy/"method.json",OUT/"proxy_diagnostics.json"])
    checks["figures_verified"]=3*len(stems)
    published=ROOT/"llm-only/comparison-30b/results/verification.json"
    frontier=ROOT/"llm-only/frontier/results/verification.json"
    if published.exists():
        current=json.loads(published.read_text())
        for p,v in current["sha256"].items():
            location=ROOT/p
            if frontier.exists() and Path(p).parent == Path("figures"):
                location=ROOT/"llm-only/comparison-30b/results/original-30b"/p
            assert sha(location)==v
        assert current["prompt_hashes_verified_per_model"]==len(ids)
        checks["current_figure_model"]=current["graph_model"]
        checks["current_study_verification"]=str(published.relative_to(ROOT))
    if frontier.exists():
        current=json.loads(frontier.read_text())
        assert current["evaluated"]==len(ids) and current["exports"]==18
        assert all(sha(ROOT/p)==v for p,v in current["sha256"].items())
        checks["current_figure_model"]=current["display_name"]
        checks["current_study_verification"]=str(frontier.relative_to(ROOT))
    checks["enrollment_rows"]=len(enroll)
    checks["sha256"]={str(p.relative_to(ROOT)):sha(p) for p in paths}
    (ROOT/"reports/verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(f"Independent scores match integrated SAE. Verified supplementary metric counts and {3*len(stems)} figure files.")

if __name__=="__main__":main()
