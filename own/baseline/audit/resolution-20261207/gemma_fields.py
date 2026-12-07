"""Compare exact spatial fields and numerical distance per speaker on each saved prediction."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

here=Path(__file__).resolve().parent
base=here.parent/"final-20261206/gemma"
field=re.compile(r"\b(azimuth_degrees|elevation_degrees|distance_(?:deci)?meters)_([12])\s*=\s*(\d+|none)\b",re.I)

def parse(text):
    entries={}
    for name,i,value in field.findall(text):
        key=(name,i)
        if key in entries:
            raise ValueError(f"Duplicate generated field {key}")
        entries[key]=None if value.lower()=="none" else int(value)
    return entries

def evaluate(folder):
    stats=defaultdict(Counter)
    rows=[]
    for p in sorted(folder.glob("T1-*.json")):
        if p.name.startswith("T1-"):
            d=json.loads(p.read_text())
            for i,(reference,prediction) in enumerate(zip(d["reference"],d["generated"],strict=True)):
                ref=parse(reference)
                pred=parse(prediction["text"])
                assert len(ref)==6
                exact=0
                for (key,spk),target in ref.items():
                    counts=stats[key]
                    counts["expected"]+=1
                    if (key,spk) not in pred:continue
                    value=pred[key,spk]
                    counts["parsed"]+=1
                    counts["exact"]+=value==target
                    exact+=value==target
                    if target is not None and value is not None:
                        err=abs(target-value)
                        counts["absolute_error_in_printed_units"]+=(min(err,360-err) if key.startswith("azimuth") else err)
                        counts["numeric_pairs"]+=1
                rows.append(dict(scene=d["id"],variant=i,fields_correct=exact,complete=exact==6,ended=prediction["ended"]))
    return dict(input=d["input"],answers=len(rows),exact_all=sum(r["complete"] for r in rows),fields=stats,rows=rows)

if __name__=="__main__":
    results={p.name:evaluate(p) for p in sorted(base.glob("tasks-*")) if len(list(p.glob("T1-*.json")))==4}
    (here/"gemma-fields.json").write_text(json.dumps(results,indent=1)+"\n")
