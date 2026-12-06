"""Bound constant hypotheses only for cohorts observed at each retained checkpoint."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
root=HERE.parents[1]/"phasecoder-continuous-rotation"
history=json.loads((root/"result.json").read_bytes())["history"]
truth=np.load(root/"predictions.npz")["truth_az"].astype("float64")
arms=["circle_correct","circle_deranged","arbitrary_correct","arbitrary_deranged"]
rows=[]
for sample in history:
    candidates={}
    for arm in arms:
        if arm not in sample:
            continue
        obs=sample[arm]
        allowed=[]
        for angle in range(-180,181,10):
            error=np.abs((truth-angle+180)%360-180)
            if (obs["emitted"]==len(truth) and obs["hits10"]==int((error<=10).sum())
                    and abs(obs["mae"]-float(error.mean()))<1e-10):
                allowed.append(angle)
        candidates[arm]=allowed
    assert {"circle_correct","arbitrary_correct"}<=candidates.keys()
    common=set.intersection(*(set(v) for v in candidates.values()))
    rows.append(dict(step=sample["step"],observed=" ".join(candidates),
                     **{k:" ".join(map(str,candidates[k])) if k in candidates else "unmeasured" for k in arms},
                     shared=" ".join(map(str,sorted(common)))))
assert not rows[0]["shared"] and rows[-1]["shared"]=="50"
with (HERE/"history.csv").open("w") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for value in (None,"50"):
    print(next((r for r in rows if r["shared"] and (value is None or value in r["shared"].split())),None))
