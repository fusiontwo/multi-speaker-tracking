"""Recount the binary physical pairs using roster geometry and the actual stored greedy token."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
STORE=ROOT/".artifacts/outputs/phasecoder-llm-20261202"
RUN=STORE/"gemma-runs/t2-physical-20261203"

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def audit(split,stage,official,tokenizer,roster):
    folder=RUN/stage
    files=list(folder.glob("*.json"))
    assert len(files)==16
    entries={(r["id"],r["condition"],r["intervention"]):r
             for r in (read(p) for p in files)}
    assert len(entries)==16
    counts={"physical":0,"zero":0}
    for item in roster["splits"][split]:
        scene=item["scene"]
        speaker,=[s for s in scene["sources"] if not s["dropped"]]
        displacement=speaker["pos"][1]-scene["array_center"][1]
        assert displacement!=0 and len(scene["mics_rel"])==8
        assert abs(sum(p[1] for p in scene["mics_rel"])/8)<1.e-5
        zero=[]
        for intervention in counts:
            hits=[]
            for pose,sign in (("native",1),("rotated",-1)):
                record=entries[scene["id"],pose,intervention]
                expected="yes" if sign*displacement>0 else "no"
                assert expected==record["expected"] and record["split"]==split
                text=tokenizer.decode([record["greedy_token_id"]]).strip().casefold().strip(".,!?")
                assert text==record["first"]
                margin=record["yes_logit"]-record["no_logit"]
                assert math.isfinite(margin)
                hits.append(text==expected and ((margin>0) if expected=="yes" else (margin<0)))
                if intervention=="zero":
                    zero.append(tuple(record[k] for k in ("projected_sha256","yes_logit","no_logit","greedy_token_id")))
            counts[intervention]+=all(hits)
        assert zero[0]==zero[1]
    assert counts["physical"]==official["correct"] and counts["zero"]==official["zero_correct"]==0
    return dict(counts=counts,total_pairs=4,source_sha256={p.name:sha(p) for p in sorted(files)})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--parent-only",action="store_true")
    action=parser.parse_args()
    roster=read(HERE/"roster.json")
    revision=read(HERE.parent/"weights.json")["revision"]
    token_file=STORE/"model"/("gemma-3n-E4B-it@"+revision)/"tokenizer.json"
    tokenizer=Tokenizer.from_file(str(token_file))
    stages={"parent":audit("train","parent-train",read(RUN/"parent-answers.json"),tokenizer,roster)}
    receipt=dict(stages=stages,roster_sha256=sha(HERE/"roster.json"),tokenizer_sha256=sha(token_file))
    dest=HERE/"parent-rescore.json"
    if not action.parent_only:
        doc=read(HERE/"result.json")
        for split in ("train","val"):
            stages[split]=audit(split,"endpoint-"+split,doc["endpoint"][split],tokenizer,roster)
        old=stages["parent"]["counts"]["physical"]
        new=stages["train"]["counts"]["physical"]
        held=stages["val"]["counts"]["physical"]
        success=(new>=3 and held>=3 and new>old)
        assert success==doc["task_learning"] and old==doc["initial_train"]
        assert sha(Path(doc["checkpoint"]))==doc["sha256"]
        updates=doc["updates"]
        assert [u["global_step"] for u in updates]==list(range(6,14))
        last={}
        for u in updates:
            batch=u["presentations"]
            assert len(batch)==len({tuple(v) for v in batch})==8
            for i in range(0,8,2):
                a,b=batch[i:i+2]
                assert a[0]==b[0] and {a[1],b[1]}=={"native","rotated"} and last.get(a[0])!=a[1]
                last[a[0]]=a[1]
        receipt.update(verified_updates=len(updates),checkpoint_sha256=doc["sha256"],
                       reduced_binary_task_pass=success,official_sft_cells=0)
        dest=HERE/"endpoint-rescore.json"
    encoded=json.dumps(receipt,indent=2)+"\n"
    if dest.exists():
        assert dest.read_text()==encoded
    else:
        temp=dest.with_suffix(".pending")
        temp.write_text(encoded)
        temp.replace(dest)
    print({k:v["counts"] for k,v in stages.items()})

if __name__=="__main__":
    main()
