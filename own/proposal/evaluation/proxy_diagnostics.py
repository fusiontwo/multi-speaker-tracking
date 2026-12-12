"""Post-lock agreement, measurement checks and condition composition."""
import itertools
import json
import re

import numpy as np
import pandas as pd
from score import IDS, OUT, ROOT

def kappa(cells):
    total=cells.sum(axis=-1)
    n00,n01,n10,n11=cells.T
    obs=(n00+n11)/total
    chance=((n00+n01)*(n00+n10)+(n11+n10)*(n11+n01))/total**2
    return np.divide(obs-chance,1-chance,out=np.full_like(obs,np.nan,dtype=float),where=chance<1)

def main():
    proxy=pd.read_csv(ROOT/"evaluation/linguistic_proxy/membership.csv",keep_default_na=False)
    joined=pd.read_csv(OUT/"joined.csv")
    df=joined.merge(proxy.drop(columns="linguistic_ambiguity_proxy"),on=IDS,validate="one_to_one")
    if len(df)!=len(joined): raise ValueError("Missing diagnostics")
    for enc in ["minilm","mpnet"]:
        df[enc+"_set"]=df[enc+"_candidates"].str.split(",").apply(set)
        df[enc+"_flag"]=df[enc+"_set"].str.len().ge(2)
    df["cell"]=df.minilm_flag.astype(int)*2+df.mpnet_flag.astype(int)
    counts=pd.crosstab(df.meeting_id,df.cell).reindex(columns=range(4),fill_value=0).to_numpy()
    rng=np.random.default_rng(20261203)
    weights=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),10000)
    total=counts.sum(axis=0)
    ks=kappa(weights@counts)
    out=dict(n=len(df),binary_counts_00_01_10_11=total.tolist(),binary_agreement=float((total[0]+total[3])/len(df)),
        binary_kappa=float(kappa(total[None,:])[0]),kappa_meeting_ci=np.nanpercentile(ks,[2.5,97.5]).tolist(),
        mean_candidate_set_jaccard=float(np.mean([len(a&b)/len(a|b) for a,b in zip(df.minilm_set,df.mpnet_set)])))
    for name in ["minilm","mpnet"]:
        # Under this null the true label is shuffled within the same meeting,
        # retaining its frequencies and the association between scores and candidate-set size.
        top=df[name+"_full_top"]
        expected_hits=0.
        for _,g in df.groupby("meeting_id"):
            speaker_freq=g.speaker.value_counts(normalize=True)
            expected_hits+=g[name+"_full_top"].map(speaker_freq).fillna(0).sum()
        out[name]=dict(positive=int(df[name+"_flag"].sum()),top1_accuracy=float(top.eq(df.speaker).mean()),
            expected_top1_within_meeting_shuffle=expected_hits/len(df),
            histories_truncated=int(df[name+"_history_tokens_truncated"].gt(0).sum()))
    df["words"]=df.text.str.replace(r"<[^>]+>"," ",regex=True).apply(lambda s:len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*",s)))
    out["groups"]={}
    for flag,g in df.groupby("linguistic_ambiguity_proxy"):
        out["groups"][str(flag)]=dict(n=len(g),meetings=g.meeting_id.nunique(),short=int(g.short_utterances.sum()),
            spatial=int(g.spatial_ambiguity.sum()),at_least_10_words=int(g.words.ge(10).sum()),over_2s=int(g.duration.gt(2).sum()),
            median_duration_s=float(g.duration.median()))
    (OUT/"proxy_diagnostics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    df.groupby(["linguistic_ambiguity_proxy","spatial_ambiguity","short_utterances"]).size().rename("n").to_csv(OUT/"proxy_subset_overlap.csv")
if __name__=="__main__":main()
