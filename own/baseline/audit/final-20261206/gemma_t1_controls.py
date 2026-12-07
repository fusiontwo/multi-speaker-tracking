"""Measure T1 fields on every development scene with identical dry audio and controlled spatial tokens."""
import hashlib
import json
from pathlib import Path

import torch


def fields(common, prediction, reference):
    predicted = common.parse_fields(prediction)
    wanted = common.parse_fields(reference)
    assert len(wanted) == 6
    results = {}
    for (field, speaker), target in wanted.items():
        key = (field,speaker)
        actual = predicted.get(key)
        numeric_error = None
        if isinstance(actual,float) and isinstance(target,float):
            if field == "azimuth_degrees":
                numeric_error = common.circ_diff(actual,target)
            elif field == "distance_meters":
                numeric_error = abs(actual-target)/10  # Appendix D prints distance in decimetres
            else:
                numeric_error = abs(actual-target)
        results[f"{field}_{speaker}"] = dict(parsed=key in predicted, correct=key in predicted and actual==target,
                                            error=numeric_error)
    return results


@torch.inference_mode()
def evaluate(common, seal, store, ck, step, fusion, acoustic, tokens, generate_reply, known):
    folder = ck.parent/f"t1-controls-{step}"
    folder.mkdir(exist_ok=True)
    with ck.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    rows = sorted((sid,qi,q) for sid,scene in store.scenes.items() for qi,q in enumerate(scene["qa"]) if q["task"]=="T1")
    assert len(rows)==32
    summary = {}
    for sid,qi,q in rows:
        path = folder/f"{sid}.json"
        if path.exists():
            row = json.loads(path.read_bytes())
            assert row["checkpoint"]==digest and row["reference"]==q["answer"] and row["qi"]==qi
        else:
            spatial=store.spatial(sid)[None].cuda()
            k=store.index[sid]["K"]
            time_order=torch.randperm(k,generator=torch.Generator().manual_seed(171))
            shuffled=spatial.clone()
            shuffled[:,:k]=spatial[:,time_order]
            prompt,_=tokens(q,q["answer"])
            audio=acoustic(store,sid)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                got={"native":generate_reply(prompt,spatial,audio),"temporal":generate_reply(prompt,shuffled,audio)}
                with fusion.proj.register_forward_hook(lambda module,args,out:torch.zeros_like(out)):
                    got["zero_projected"]=generate_reply(prompt,spatial,audio)
            row=dict(id=sid,qi=qi,checkpoint=digest,step=step,reference=q["answer"],frames=k,
                     previously_in_four_pairs=sid in known,source_ids=[s["utt"] for s in store.scenes[sid]["sources"]],
                     predictions=got,fields={m:fields(common,v["text"],q["answer"]) for m,v in got.items()})
            seal(path,row)
        for group in ("all","previous_four" if sid in known else "other_development"):
            for mode,entries in row["fields"].items():
                result=summary.setdefault(group,{}).setdefault(mode,dict(n=0,all_fields_correct=0,fields={}))
                result["n"]+=1
                result["all_fields_correct"]+=all(r["correct"] for r in entries.values())
                for key,r in entries.items():
                    field=key.rsplit("_",1)[0]
                    counts=result["fields"].setdefault(field,dict(expected=0,parsed=0,correct=0,numeric_pairs=0,absolute_error_sum=0.))
                    counts["expected"]+=1
                    counts["parsed"]+=r["parsed"]
                    counts["correct"]+=r["correct"]
                    if r["error"] is not None:
                        counts["numeric_pairs"]+=1
                        counts["absolute_error_sum"]+=r["error"]
    seal(folder/"summary.json",dict(step=step,checkpoint=digest,split="val",n=32,units=["degree","degree","metre"],
                                    results=summary))
