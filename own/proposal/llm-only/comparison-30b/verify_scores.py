"""Independent check of the raw counts used by all six 30B figures."""
import itertools
from pathlib import Path
import re
import subprocess

import kaldialign
import numpy as np
import pandas as pd
from PIL import Image
from whisper_like import EnglishTextNormalizer

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"evaluation/results/lsv-30b"
GROUPS={"All":"all","Linguistic Ambiguity (proxy)":"linguistic_ambiguity_proxy",
        "Spatial Ambiguity":"spatial_ambiguity","Short Utterances":"short_utterances"}


def streams(rows, speaker):
    return [" ".join(g.words).split() for _,g in rows.groupby(speaker)]


def verify_meeting(frame, model, ref):
    hyp=frame[frame[f"{model}_inference_status"]=="ok"]
    label=f"{model}_predicted_speaker"
    times=pd.crosstab(frame.speaker.loc[hyp.index],hyp[label],values=hyp.duration,
                      aggfunc="sum").fillna(0.)
    n=max(times.shape)
    durations=np.zeros((n,n))
    durations[:times.shape[0],:times.shape[1]]=times.to_numpy()
    best=max(sum(durations[i,j] for i,j in enumerate(p)) for p in itertools.permutations(range(n)))
    assert np.isclose(frame.duration.sum(),ref.reference_seconds)
    assert np.isclose(frame.duration.sum()-hyp.duration.sum(),ref.missed_seconds)
    assert np.isclose(hyp.duration.sum()-best,ref.confused_seconds)
    assert ref.false_alarm_seconds==0 and ref.n==len(frame)
    a,b=streams(frame,"speaker"),streams(hyp,label)
    n=max(len(a),len(b))
    costs=[[kaldialign.edit_distance(s,t)["total"] for t in b+[[]]*(n-len(b))] for s in a+[[]]*(n-len(a))]
    edits=min(sum(costs[i][j] for i,j in enumerate(p)) for p in itertools.permutations(range(n)))
    assert edits==ref.edits and sum(map(len,a))==ref.reference_words


def main(output=OUT, figure_dir=None, astra=None):
    if figure_dir is None:
        regenerated=ROOT/"llm-only/comparison-30b/results/regenerated-figures"
        figure_dir=regenerated if (ROOT/"llm-only/frontier/results/verification.json").exists() else ROOT/"figures"
    rows=pd.read_csv(output/"joined.csv").sort_values(["meeting_id","start_time","end_time","utterance_id"])
    rows["words"]=rows.text.map(EnglishTextNormalizer())
    sources={"L":ROOT/"llm-only/comparison-30b/results/30b","S":ROOT/"spatial-only/results",
             "V":ROOT/"acoustic-only/results"}
    if astra is not None:
        sources["Astra"]=astra
    keys=["meeting_id","utterance_id","start_time","end_time","duration"]
    for model,source in sources.items():
        raw=pd.read_csv(source/"predictions.csv",keep_default_na=False)
        aligned=rows.merge(raw,on=keys,validate="one_to_one")
        assert len(aligned)==len(rows) and (aligned.predicted_speaker==aligned[f"{model}_predicted_speaker"].fillna("")).all()
        assert (aligned.inference_status==aligned[f"{model}_inference_status"]).all()
    details=pd.read_csv(output/"oracle_metrics_by_meeting.csv").set_index(["group","meeting_id","model"])
    metrics=pd.read_csv(output/"metrics.csv").set_index(["group","model"])
    extra=pd.read_csv(output/"oracle_metrics.csv").set_index(["group","model","metric"])
    for group,flag in GROUPS.items():
        part=rows[rows[flag]==1]
        for model in sources:
            for mid,frame in part.groupby("meeting_id"):
                verify_meeting(frame,model,details.loc[group,mid,model])
            err=(part[f"{model}_predicted_speaker"]!=part.speaker)|(part[f"{model}_inference_status"]!="ok")
            r=metrics.loc[group,model]
            assert len(part)==r.n and err.sum()==r.errors and np.isclose(100*err.mean(),r.sae)
            assert np.isclose(r.delta_pp,r.sae-metrics.loc["All",model].sae)
            totals=details.xs((group,model),level=("group","model")).sum()
            for name,numer,denom in [("DER",totals.missed_seconds+totals.confused_seconds,totals.reference_seconds),
                                     ("Miss",totals.missed_seconds,totals.reference_seconds),
                                     ("cpWER",totals.edits,totals.reference_words)]:
                r=extra.loc[group,model,name]
                assert np.allclose([r.numerator,r.denominator,r.rate],[numer,denom,100*numer/denom])
    pairs=pd.read_csv(output/"error_overlap.csv")
    assert len(pairs)==len(list(itertools.combinations(sources,2)))
    for r in pairs.itertuples():
        a,b=(r.first_model,r.second_model) if "first_model" in pairs else r.pair
        assert (rows[a]&rows[b]).sum()==r.intersection and (rows[a]|rows[b]).sum()==r.union
    for stem in ["motivation","error_increase","error_overlap","der","miss","cpwer"]:
        base=figure_dir/stem
        pdf=base.with_suffix(".pdf")
        groups=list(GROUPS)[int(stem=="error_increase"):]
        counts=(pairs.union.to_list() if stem=="error_overlap"
                else [metrics.loc[group,"L"].n for group in groups])
        count_labels=sorted(f"(n={int(n):,})" for n in counts)
        for content in [subprocess.check_output(["pdftotext","-layout",pdf,"-"],text=True),
                        base.with_suffix(".svg").read_text()]:
            assert "Qwen3-30B-A3B-Instruct-2507" in content and "Qwen3-4B-Instruct-2507" not in content
            assert ("GPT-6.2 Astra" in content)==(astra is not None)
            n_label = ("n = Utterances with at least one model error" if stem=="error_overlap"
                       else "n = Number of evaluation utterances in each group")
            assert all(t in content for t in ["SRP-PHAT","ECAPA-TDNN",n_label])
            assert "Oracle " not in content and "(proxy)" not in content
            if stem=="error_overlap":
                expected = "↑ More shared errors"
            elif stem=="error_increase":
                expected = "+ higher error rate than All\n− lower error rate than All"
            elif stem=="miss" and extra.xs("Miss",level="metric").rate.eq(0).all():
                expected = "Annotated boundaries · every segment received a speaker ID"
            else:
                expected = "↓ Lower is better"
            for line in expected.splitlines():
                assert line in " ".join(content.split()), (stem,line)
            assert "Higher is better" not in content
            assert ("Lower is better" in content)==(expected=="↓ Lower is better")
            assert sorted(re.findall(r"\(n=[\d,]+\)",content))==count_labels
            if stem=="error_overlap":
                assert all(f"{r.jaccard_pct:.2f}% ({r.intersection}/{r.union})" in content
                           for r in pairs.itertuples())
        assert "TimesNewRoman" in subprocess.check_output(["pdffonts",pdf],text=True)
        with Image.open(base.with_suffix(".png")) as img:
            img.verify()
    print(f"PASS: {len(sources)} raw prediction streams, {len(rows)} shared utterances, {len(details)} meeting/group/model scores, 18 figure exports.")


if __name__=="__main__":
    main()
