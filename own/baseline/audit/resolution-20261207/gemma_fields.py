"""Compare exact spatial fields and numerical distance per speaker on each saved prediction."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
base=here.parent/"final-20261206/gemma"
sys.path.insert(0,str(here.parents[1]/"recipes/phasecoder_llm_20261202"))
import pllm_common as C

def parse(text):
    entries={}
    for name,i,value in C.FIELD_RE.findall(text):
        if name.lower()=="transcript":
            continue
        key=("distance_meters" if name.lower().startswith("distance") else name.lower(),i)
        if key in entries:
            raise ValueError(f"Duplicate generated field {key}")
        if value.lower()=="none":
            entries[key]=None
        elif not value.startswith("["):
            entries[key]=float(value)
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
                        counts["absolute_error_in_printed_units"]+=(C.circ_diff(target,value) if key.startswith("azimuth") else err)
                        counts["numeric_pairs"]+=1
                rows.append(dict(scene=d["id"],variant=i,fields_correct=exact,complete=exact==6,ended=prediction["ended"]))
    return dict(input=d["input"],answers=len(rows),exact_all=sum(r["complete"] for r in rows),fields=stats,rows=rows)

if __name__=="__main__":
    results={p.name:evaluate(p) for p in sorted(base.glob("tasks-*")) if len(list(p.glob("T1-*.json")))==4}
    (here/"gemma-fields.json").write_text(json.dumps(results,indent=1)+"\n")
