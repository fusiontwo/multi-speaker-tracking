"""Measure T1 fields on every development scene with identical dry audio and controlled spatial tokens."""
import hashlib
import json
import os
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


def archive_checkpoint(ck, step):
    """Pin the trainer's atomic save while the writer still owns this step."""
    with ck.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    archive = ck.parent/"checkpoints"/f"t1-first-{step:05d}.pt"
    archive.parent.mkdir(exist_ok=True)
    try:
        os.link(ck,archive)
    except FileExistsError:
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError(f"Archived step {step} has different weights or optimizer state")
    return digest


@torch.inference_mode()
def evaluate(common, seal, store, ck, step, fusion, acoustic, tokens, generate_reply, known):
    folder = ck.parent/f"t1-controls-{step}"
    folder.mkdir(exist_ok=True)
    digest = archive_checkpoint(ck, step)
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


@torch.inference_mode()
def opposite_bearings(common, seal, store, ck, step, acoustic, tokens, generate_reply):
    """Keep dry audio and the user question fixed while rotating the physical reference frame."""
    import numpy as np

    manifest = Path(__file__).resolve().parent.parent/"resolution-20261207/gemma-t1-bearings.json"
    roster = json.loads(manifest.read_bytes())["rows"]
    folder = ck.parent/f"t1-controls-{step}"
    import sys
    sys.path.insert(0,str(manifest.parent))
    from gemma_bearing_scores import compare
    results = {}
    bearings = []
    for sid, spec in roster.items():
        original = json.loads((folder/f"{sid}.json").read_bytes())
        target = folder/f"bearings-{sid}.json"
        if not target.exists():
            q = store.scenes[sid]["qa"][spec["qi"]]
            assert q["answer"] == original["reference"] == spec["answers"][0]
            path = Path(spec["path"])
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest() == spec["sha256"]
            with np.load(path) as pair:
                ref, rot = (torch.from_numpy(pair[k].astype("float32"))[None].cuda() for k in ("native","rotated"))
            dry = acoustic(store,sid)
            prompt,_ = tokens(q,q["answer"])
            exact = torch.equal(ref[0].cpu(),store.spatial(sid))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                a = original["predictions"]["native"] if exact else generate_reply(prompt,ref,dry)
                b = generate_reply(prompt,rot,dry)
            answers = spec["answers"]
            seal(target,dict(id=sid,step=step,checkpoint=original["checkpoint"],pair_sha256=spec["sha256"],
                reference=answers,generated=[a,b],original_features_reused=exact,
                native_fields=fields(common,a["text"],answers[0]),rotated_fields=fields(common,b["text"],answers[1])))
        result = json.loads(target.read_bytes())
        assert result["checkpoint"] == original["checkpoint"] and result["pair_sha256"] == spec["sha256"]
        bearings.append((sid,result["reference"],result["generated"]))
        results[sid] = dict(reference_changed=result["reference"][0]!=result["reference"][1],
            text_changed=result["generated"][0]["text"]!=result["generated"][1]["text"],
            both_answers_exact=all(field["correct"] for side in ("native_fields","rotated_fields")
                                   for field in result[side].values()))
    seal(folder/"bearings-summary.json",dict(step=step,recordings=len(results),results=results,
                                            speaker_rotation=compare(bearings)))
