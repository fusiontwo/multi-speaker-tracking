"""Descriptive evidence for failure interpretation, computed only after truth join."""
import json

import numpy as np
import pandas as pd
from score import ROOT, OUT, IDS

def details(folder):
    path=ROOT/folder/"results/details.jsonl"
    return {(v["meeting_id"],v["utterance_id"]):v for v in map(json.loads,path.read_text().splitlines())}

def main():
    records=pd.read_csv(OUT/"joined.csv")
    voice=details("acoustic-only")
    space=details("spatial-only")
    audit=pd.read_csv(ROOT/"reports/array_check.csv")
    rows=[]
    for r in records.itertuples(index=False):
        key=(r.meeting_id,r.utterance_id)
        cosine=voice[key].get("cosine_similarity",{})
        angle=space[key].get("angular_distance",{})
        truth=r.speaker
        rows.append(dict(meeting_id=r.meeting_id,utterance_id=r.utterance_id,
            voice_true_cosine=cosine.get(truth,np.nan),
            voice_cosine_margin=cosine[truth]-max(v for s,v in cosine.items() if s!=truth) if cosine else np.nan,
            spatial_true_distance_deg=angle.get(truth,np.nan),
            spatial_margin_deg=min(v for s,v in angle.items() if s!=truth)-angle[truth] if angle else np.nan))
    diag=pd.DataFrame(rows)
    diag.to_csv(OUT/"attribution_margins.csv",index=False)
    full=records.merge(diag,on=IDS,validate="one_to_one").merge(audit[["meeting_id","nominal_lower"]],on="meeting_id",validate="many_to_one")
    summary=[]
    for field in ["short_utterances","spatial_ambiguity","nominal_lower"]:
        for flag,group in full.groupby(field):
            summary.append(dict(comparison=field,member=int(flag),n=len(group),meetings=group.meeting_id.nunique(),
                median_duration=group.duration.median(),voice_scorable=int(group.voice_cosine_margin.notna().sum()),
                median_true_cosine=group.voice_true_cosine.median(),median_cosine_margin=group.voice_cosine_margin.median(),
                spatial_scorable=int(group.spatial_margin_deg.notna().sum()),
                median_true_distance_deg=group.spatial_true_distance_deg.median(),median_angular_margin_deg=group.spatial_margin_deg.median(),
                **{m:100*group[m].mean() for m in "LSV"}))
    pd.DataFrame(summary).to_csv(OUT/"condition_diagnostics.csv",index=False)
if __name__=="__main__": main()
